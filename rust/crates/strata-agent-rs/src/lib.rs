//! Native Rust Agent Harness (`strata-agent-rs`).
//!
//! Replaces the 185-package `@deepseek-ai/dsh` Node.js Harness plus `app/host/server/agent/*.mjs`,
//! `app/host/server/visual-browser*.mjs`, `app/host/server/web-search-*.mjs`,
//! `app/host/server/cognitive-memory.mjs`, and `app/host/server/workspace-index.mjs`.

pub mod documents;
pub mod engine;
pub mod mcp_client;
pub mod memory;
pub mod ram_rag;
pub mod tools;
pub mod visual_browser;
pub mod web;

use std::path::PathBuf;
use std::sync::Arc;

use strata_core::agent_api::{AgentBackend, HubEventFn};

pub use engine::NativeAgentEngine;

/// Construct the default native Rust `AgentBackend` implementation (`NativeAgentEngine`).
pub fn create_default_backend(
    data_dir: PathBuf,
    on_hub_event: HubEventFn,
) -> Arc<dyn AgentBackend> {
    Arc::new(NativeAgentEngine::new(data_dir, on_hub_event))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::{Cursor, Write};
    use std::path::Path;
    use std::time::Duration;

    use parking_lot::Mutex;
    use serde_json::{json, Value};
    use strata_core::agent_api::{
        AgentEndpoint, AgentFrameSink, AgentTurnRequest, CancelToken,
    };
    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    fn noop_hub() -> HubEventFn {
        Arc::new(|_event: &str, _payload: Value| {})
    }

    fn make_test_endpoint(base_url: String) -> AgentEndpoint {
        AgentEndpoint {
            instance_id: Some("local-nemochonk".to_string()),
            base_url,
            api_key: String::new(),
            model_id: "maya-nemochonk-35b".to_string(),
            label: "NemoChonk 35B".to_string(),
            arch: Some("qwen3_6_moe".to_string()),
            protocol: "openai-chat".to_string(),
            context_max: 65_536,
            slots: 2,
            vision: true,
            remote_model: false,
            reasoning_effort: None,
            reasoning_budget_tokens: None,
            extra_sampling: json!({}),
            mcp_servers: json!({}),
            mcp_timeout_s: Some(15),
        }
    }

    fn make_turn_request(
        chat_id: &str,
        message: &str,
        mode: &str,
        workspace_path: PathBuf,
        base_url: String,
    ) -> AgentTurnRequest {
        AgentTurnRequest {
            chat_id: chat_id.to_string(),
            request_id: Some(format!("req-{chat_id}")),
            message: message.to_string(),
            history: Vec::new(),
            images: Vec::new(),
            attached_files: Vec::new(),
            workspace_path,
            skills_dir: None,
            applied_skills: Vec::new(),
            system_prompt_extra: None,
            mode: mode.to_string(),
            light_tools: false,
            plan_id: None,
            goal_action: None,
            client_time_zone: Some("UTC".to_string()),
            endpoint: make_test_endpoint(base_url),
            tools_settings: json!({}),
            compaction_settings: json!({}),
            helper_limit_ms: 15_000,
        }
    }

    // =========================================================================
    // 1. RAM-RAG Per-Conversation Isolation, Rollover, Checkpoint Stability,
    //    Verbatim `context_recall`, & Absence of `workflow` Tool
    // =========================================================================

    #[test]
    fn test_ram_rag_per_conversation_isolation_rollover_checkpoint_and_no_workflow() {
        let tmp = TempDir::new().expect("tempdir");
        let manager = ram_rag::RamRagManager::new(tmp.path());

        // Budget resolution checks
        assert_eq!(ram_rag::resolve_active_budget(65_536, None), Some(24_000));
        assert_eq!(ram_rag::resolve_active_budget(16_384, Some(50_000)), Some(10_649));
        assert_eq!(ram_rag::resolve_active_budget(65_536, Some(0)), None);

        // Verify `workflow` is NEVER exposed in native schemas, planning group, or `project_tools`
        let mut catalog = tools::build_native_tool_schemas(true);
        assert!(
            !catalog.iter().any(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some("workflow")
            }),
            "native catalog must never contain `workflow`"
        );
        // Even if an external catalog injected `workflow`, `project_tools` must strip it in both light and full modes
        catalog.push(json!({
            "type": "function",
            "function": { "name": "workflow", "description": "bad", "parameters": { "type": "object" } }
        }));
        let light_projected = manager.project_tools("chat-alpha", &catalog, true);
        assert!(!light_projected
            .iter()
            .any(|t| t["function"]["name"] == "workflow"));
        manager
            .activate_tool_group("chat-alpha", "planning")
            .expect("activate planning");
        let after_planning = manager.project_tools("chat-alpha", &catalog, true);
        assert!(
            !after_planning
                .iter()
                .any(|t| t["function"]["name"] == "workflow"),
            "`planning` group must never advertise `workflow`"
        );
        let full_projected = manager.project_tools("chat-alpha", &catalog, false);
        assert!(!full_projected
            .iter()
            .any(|t| t["function"]["name"] == "workflow"));

        // Build multi-turn history for Chat Alpha exceeding 8_192 active tokens so rollover archives older balanced turns
        let secret_alpha = "OMEGA_QUANTUM_LATTICE_KEY_9941_VERBATIM";
        let mut alpha_msgs = vec![json!({
            "role": "system",
            "content": "System instructions for Chat Alpha."
        })];
        for turn_i in 0..6 {
            alpha_msgs.push(json!({
                "role": "user",
                "content": format!("Alpha turn {turn_i}: inspect subsystem {turn_i} and keep notes.")
            }));
            let tc_id = format!("call_alpha_{turn_i}");
            alpha_msgs.push(json!({
                "role": "assistant",
                "content": format!("Reading subsystem {turn_i}..."),
                "tool_calls": [{
                    "id": tc_id,
                    "type": "function",
                    "function": { "name": "read", "arguments": format!("{{\"file_path\":\"src/mod_{turn_i}.rs\"}}") }
                }]
            }));
            let big_payload = if turn_i == 1 {
                format!(
                    "Header line for mod_1\nSecret token: {secret_alpha}\n[media pointer (video: clips/demo_alpha.mp4)]\n{}",
                    "pub fn compute_kernel_step(x: f32) -> f32 { x * 1.4142135 }\n".repeat(160)
                )
            } else {
                "pub fn helper_line() -> usize { 42 }\n".repeat(180)
            };
            alpha_msgs.push(json!({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": "read",
                "content": big_payload,
            }));
            alpha_msgs.push(json!({
                "role": "assistant",
                "content": format!("Completed analysis for subsystem {turn_i}.")
            }));
        }
        // Include a `todo_write` call so we verify checklist state is preserved in `[RAM-RAG Archive Checkpoint]`
        alpha_msgs.insert(
            2,
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_todo_1",
                    "type": "function",
                    "function": {
                        "name": "todo_write",
                        "arguments": "{\"todos\":[{\"content\":\"Verify KV prefix stability\",\"status\":\"in_progress\"}]}"
                    }
                }]
            }),
        );
        alpha_msgs.insert(
            3,
            json!({
                "role": "tool",
                "tool_call_id": "call_todo_1",
                "name": "todo_write",
                "content": "Updated checklist."
            }),
        );
        alpha_msgs.push(json!({
            "role": "user",
            "content": "Now summarize our latest step."
        }));

        let proj_1 = manager
            .project_active_window("chat-alpha", &alpha_msgs, 32_768, 800, 1.0, Some(8_192))
            .expect("project alpha 1");
        assert!(proj_1.rolled_over, "expected rollover archiving");
        assert_eq!(proj_1.messages[0]["role"], "system");
        let cp_1 = proj_1.messages[1]["content"]
            .as_str()
            .expect("checkpoint string")
            .to_string();
        assert!(
            cp_1.starts_with(ram_rag::RAM_RAG_MARKER),
            "message right after system must be pinned RAM-RAG checkpoint, got: {cp_1}"
        );
        assert!(
            cp_1.contains("clips/demo_alpha.mp4"),
            "checkpoint must preserve media pointers"
        );
        assert!(
            cp_1.contains("Verify KV prefix stability"),
            "checkpoint must preserve latest todo_write state"
        );

        // Deterministic checkpoint stability: appending a follow-up small turn must NOT mutate message[1]!
        let mut alpha_followup = alpha_msgs.clone();
        alpha_followup.push(json!({
            "role": "assistant",
            "content": "Here is the summary."
        }));
        alpha_followup.push(json!({
            "role": "user",
            "content": "Quick follow-up question."
        }));
        let proj_2 = manager
            .project_active_window(
                "chat-alpha",
                &alpha_followup,
                32_768,
                800,
                1.0,
                Some(8_192),
            )
            .expect("project alpha 2");
        assert!(
            !proj_2.rolled_over,
            "small follow-up within headroom must reuse pinned epoch without rolling over"
        );
        assert_eq!(
            proj_2.messages[1]["content"].as_str(),
            Some(cp_1.as_str()),
            "pinned RAM-RAG checkpoint must remain 100% byte-identical across turns for local KV cache reuse"
        );

        // Verify FTS5 BM25 query & exact `chunk_id` recall return verbatim text (not nested metadata)
        let fts_recall = manager
            .recall(
                "chat-alpha",
                Some("OMEGA_QUANTUM_LATTICE_KEY_9941_VERBATIM"),
                None,
                None,
                Some(3),
            )
            .expect("fts recall");
        assert!(
            fts_recall.contains(secret_alpha),
            "FTS5 recall must return verbatim archived content: {fts_recall}"
        );
        assert!(!fts_recall.contains(ram_rag::ARCHIVED_STUB_MARKER));

        let exact_chunk_recall = manager
            .recall("chat-alpha", None, Some(&json!(1)), None, Some(1))
            .expect("chunk_id recall");
        assert!(
            exact_chunk_recall.contains("[#c1 ·")
                && exact_chunk_recall.contains("Alpha turn 0: inspect subsystem 0 and keep notes."),
            "exact chunk_id recall must return chunk #c1 verbatim: {exact_chunk_recall}"
        );

        // Verify strict per-conversation SQLite isolation: Chat Beta has its own separate `.sqlite` file
        let mut beta_msgs = vec![
            json!({ "role": "system", "content": "System instructions for Chat Beta." }),
            json!({ "role": "user", "content": "Beta topic: sourdough hydration ratios." }),
            json!({ "role": "assistant", "content": "78% hydration works well for country loaves. ".repeat(120) }),
        ];
        manager
            .force_compact("chat-beta", &beta_msgs, "compact beta")
            .expect("compact beta");
        beta_msgs.clear();

        let alpha_db = manager.db_path_for("chat-alpha");
        let beta_db = manager.db_path_for("chat-beta");
        assert_ne!(alpha_db, beta_db);
        assert!(alpha_db.exists());
        assert!(beta_db.exists());

        let cross_leak_check = manager
            .recall(
                "chat-beta",
                Some("OMEGA_QUANTUM_LATTICE_KEY_9941_VERBATIM"),
                None,
                None,
                Some(5),
            )
            .expect("beta recall");
        assert!(
            !cross_leak_check.contains(secret_alpha),
            "Chat Beta must NEVER see Chat Alpha's archived RAM-RAG context!"
        );

        // `forget("chat-alpha")` removes Chat Alpha's SQLite DB cleanly while leaving Chat Beta intact
        manager.forget("chat-alpha");
        assert!(!alpha_db.exists(), "forget must delete chat-alpha's sqlite file");
        assert!(beta_db.exists(), "chat-beta's sqlite file must remain untouched");
    }

    // =========================================================================
    // 2. Rich `documents.rs` Extraction Tests (.docx, .xlsx, .pptx, .sdlppx,
    //    .psd 8BPS + layer names, .zip, and raw ELF binary)
    // =========================================================================

    fn build_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for (name, data) in entries {
                zw.start_file(*name, opts).expect("start zip entry");
                zw.write_all(data).expect("write zip entry");
            }
            zw.finish().expect("finish zip");
        }
        buf.into_inner()
    }

    fn build_psd_fixture_bytes() -> Vec<u8> {
        let mut b = Vec::new();
        // 1. File Header (26 bytes): `8BPS`, version=1, 6 reserved zero bytes, channels=4, height=720, width=1280, depth=8, color_mode=3 (RGB)
        b.extend_from_slice(b"8BPS");
        b.extend_from_slice(&1u16.to_be_bytes());
        b.extend_from_slice(&[0u8; 6]);
        b.extend_from_slice(&4u16.to_be_bytes());
        b.extend_from_slice(&720u32.to_be_bytes());
        b.extend_from_slice(&1280u32.to_be_bytes());
        b.extend_from_slice(&8u16.to_be_bytes());
        b.extend_from_slice(&3u16.to_be_bytes());

        // 2. Color Mode Data Section: length = 0
        b.extend_from_slice(&0u32.to_be_bytes());

        // 3. Image Resources Section: length = 0
        b.extend_from_slice(&0u32.to_be_bytes());

        // 4. Layer and Mask Information Section
        let mut layer_info = Vec::new();
        // Layer count = 2
        layer_info.extend_from_slice(&2i16.to_be_bytes());

        for (name, top, left, bottom, right) in [
            ("Background Sky", 0i32, 0i32, 720i32, 1280i32),
            ("Hero Logo Layer", 100i32, 240i32, 360i32, 840i32),
        ] {
            layer_info.extend_from_slice(&top.to_be_bytes());
            layer_info.extend_from_slice(&left.to_be_bytes());
            layer_info.extend_from_slice(&bottom.to_be_bytes());
            layer_info.extend_from_slice(&right.to_be_bytes());
            // num_channels = 4 (each 6 bytes in v1: channel_id u16 + data_len u32)
            layer_info.extend_from_slice(&4u16.to_be_bytes());
            for ch_id in [0i16, 1, 2, -1] {
                layer_info.extend_from_slice(&ch_id.to_be_bytes());
                layer_info.extend_from_slice(&2u32.to_be_bytes());
            }
            // Blend mode signature `8BIM`, blend key `norm`, opacity=255, clipping=0, flags=0 (visible), filler=0
            layer_info.extend_from_slice(b"8BIM");
            layer_info.extend_from_slice(b"norm");
            layer_info.extend_from_slice(&[255u8, 0u8, 0u8, 0u8]);

            // Extra data field: mask_len=0 (4B) + blending_ranges_len=0 (4B) + Pascal name padded to 4B
            let mut extra = Vec::new();
            extra.extend_from_slice(&0u32.to_be_bytes());
            extra.extend_from_slice(&0u32.to_be_bytes());
            let nb = name.as_bytes();
            extra.push(nb.len() as u8);
            extra.extend_from_slice(nb);
            while (1 + nb.len() + (extra.len() - 8 - 1 - nb.len())) % 4 != 0 {
                extra.push(0);
            }
            layer_info.extend_from_slice(&(extra.len() as u32).to_be_bytes());
            layer_info.extend_from_slice(&extra);
        }

        let mut layer_and_mask = Vec::new();
        layer_and_mask.extend_from_slice(&(layer_info.len() as u32).to_be_bytes());
        layer_and_mask.extend_from_slice(&layer_info);

        b.extend_from_slice(&(layer_and_mask.len() as u32).to_be_bytes());
        b.extend_from_slice(&layer_and_mask);
        b
    }

    #[test]
    fn test_documents_rich_formats_extraction() {
        let tmp = TempDir::new().expect("tempdir");

        // 1. Word (.docx)
        let docx_path = tmp.path().join("spec.docx");
        let docx_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:r><w:t>PolyStrata Architecture Specification</w:t></w:r></w:p>
                <w:tbl>
                  <w:tr>
                    <w:tc><w:p><w:r><w:t>Module</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>Language</w:t></w:r></w:p></w:tc>
                  </w:tr>
                  <w:tr>
                    <w:tc><w:p><w:r><w:t>strata-agent-rs</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>Rust</w:t></w:r></w:p></w:tc>
                  </w:tr>
                </w:tbl>
              </w:body>
            </w:document>"#;
        fs::write(&docx_path, build_zip_bytes(&[("word/document.xml", docx_xml)])).unwrap();
        let docx_out = documents::read_document(&docx_path, None, None).expect("read docx");
        assert!(docx_out.text.contains("PolyStrata Architecture Specification"));
        assert!(docx_out.text.contains("strata-agent-rs\tRust"));

        // 2. Excel (.xlsx)
        let xlsx_path = tmp.path().join("metrics.xlsx");
        let shared_strings = br#"<?xml version="1.0" encoding="UTF-8"?>
            <sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <si><t>Model</t></si>
              <si><t>ThroughputTPS</t></si>
              <si><t>NemoChonk-35B</t></si>
            </sst>"#;
        let sheet1 = br#"<?xml version="1.0" encoding="UTF-8"?>
            <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <sheetData>
                <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
                <row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>148.5</v></c></row>
              </sheetData>
            </worksheet>"#;
        fs::write(
            &xlsx_path,
            build_zip_bytes(&[
                ("xl/sharedStrings.xml", shared_strings),
                ("xl/worksheets/sheet1.xml", sheet1),
            ]),
        )
        .unwrap();
        let xlsx_out = documents::read_document(&xlsx_path, None, None).expect("read xlsx");
        assert!(xlsx_out.text.contains("Model\tThroughputTPS"));
        assert!(xlsx_out.text.contains("NemoChonk-35B\t148.5"));

        // 3. PowerPoint (.pptx)
        let pptx_path = tmp.path().join("deck.pptx");
        let slide1 = br#"<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide One Title</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let slide2 = br#"<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide Two Benchmark</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let notes1 = br#"<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Speaker note for slide one</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>"#;
        fs::write(
            &pptx_path,
            build_zip_bytes(&[
                ("ppt/slides/slide2.xml", slide2),
                ("ppt/slides/slide1.xml", slide1),
                ("ppt/notesSlides/notesSlide1.xml", notes1),
            ]),
        )
        .unwrap();
        let pptx_out = documents::read_document(&pptx_path, None, None).expect("read pptx");
        let pos1 = pptx_out.text.find("Slide One Title").expect("slide 1");
        let pos2 = pptx_out.text.find("Slide Two Benchmark").expect("slide 2");
        assert!(pos1 < pos2, "slides must be ordered numerically");
        assert!(pptx_out.text.contains("Speaker note for slide one"));

        // 4. Trados Studio Package (.sdlppx containing embedded .sdlxliff)
        let sdlppx_path = tmp.path().join("localization.sdlppx");
        let sdlxliff = r#"<?xml version="1.0" encoding="UTF-8"?>
            <xliff version="1.2" xmlns:sdl="http://sdl.com/FileTypes/SdlXliff/1.0">
              <file original="ui.json" source-language="en-US" target-language="ja-JP">
                <body>
                  <trans-unit id="tu_42">
                    <source>Start local engine</source>
                    <seg-source><mrk mtype="seg" mid="42">Start local engine</mrk></seg-source>
                    <target><mrk mtype="seg" mid="42">ローカルエンジンを起動</mrk></target>
                    <sdl:seg-defs><sdl:seg id="42" conf="Translated"/></sdl:seg-defs>
                  </trans-unit>
                </body>
              </file>
            </xliff>"#
            .as_bytes();
        fs::write(
            &sdlppx_path,
            build_zip_bytes(&[("ja-JP/ui.json.sdlxliff", sdlxliff)]),
        )
        .unwrap();
        let sdlppx_out = documents::read_document(&sdlppx_path, None, None).expect("read sdlppx");
        assert!(
            sdlppx_out.text.contains("[TU #tu_42.42 | Translated] Start local engine -> ローカルエンジンを起動")
                || sdlppx_out.text.contains("[TU #42 | Translated] Start local engine -> ローカルエンジンを起動")
                || sdlppx_out.text.contains("[TU #tu_42 | Translated] Start local engine -> ローカルエンジンを起動"),
            "unexpected sdlppx output: {}",
            sdlppx_out.text
        );

        // 5. Adobe Photoshop (.psd `8BPS` header + layer names)
        let psd_path = tmp.path().join("banner.psd");
        fs::write(&psd_path, build_psd_fixture_bytes()).unwrap();
        let psd_out = documents::read_document(&psd_path, None, None).expect("read psd");
        assert!(psd_out.text.contains("1280 x 720"), "psd dimensions missing: {}", psd_out.text);
        assert!(psd_out.text.contains("RGB"), "psd color mode missing: {}", psd_out.text);
        assert!(psd_out.text.contains("Background Sky"), "psd layer 1 missing: {}", psd_out.text);
        assert!(psd_out.text.contains("Hero Logo Layer"), "psd layer 2 missing: {}", psd_out.text);

        // 6. Generic `.zip` archive listing
        let zip_path = tmp.path().join("bundle.zip");
        fs::write(
            &zip_path,
            build_zip_bytes(&[
                ("README.txt", b"hello archive"),
                ("assets/config.json", b"{\"ok\":true}"),
            ]),
        )
        .unwrap();
        let zip_out = documents::read_document(&zip_path, None, None).expect("read zip");
        assert!(zip_out.text.contains("README.txt"));
        assert!(zip_out.text.contains("assets/config.json"));

        // 7. Arbitrary ELF binary file (magic byte detection + printable strings + hex dump)
        let bin_path = tmp.path().join("firmware.bin");
        let mut raw_elf = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
        raw_elf.extend_from_slice(&[0u8; 24]);
        raw_elf.extend_from_slice(b"POLYSTRATA_EMBEDDED_SYMBOL_V1\0");
        raw_elf.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef, 0x00, 0xff]);
        fs::write(&bin_path, &raw_elf).unwrap();
        let bin_out = documents::read_document(&bin_path, None, None).expect("read bin");
        assert!(bin_out.text.contains("ELF"), "expected ELF magic identification: {}", bin_out.text);
        assert!(bin_out.text.contains("POLYSTRATA_EMBEDDED_SYMBOL_V1"));
        assert!(bin_out.text.contains("7f 45 4c 46"));
    }

    // =========================================================================
    // 3. Native File, Search & Shell Tools + Cognitive Memory & Workspace Search
    // =========================================================================

    #[tokio::test]
    async fn test_file_search_shell_tools_and_cognitive_memory() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = tmp.path().join("workspace");
        let data_dir = tmp.path().join("data");
        let secret_blocked = tmp.path().join("private-vault");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&secret_blocked).unwrap();
        fs::write(secret_blocked.join("keys.txt"), "TOP_SECRET").unwrap();

        let claims = tools::FolderClaims::new();
        claims.begin(&ws, "req-1");
        let mut tracker = tools::DeliverableTracker::new(&ws, Some(&claims), "req-1");
        tracker.snapshot();

        // `write` tool + deliverable frame check
        let w_res = tools::exec_write_tool(
            &ws,
            &json!({
                "file_path": "src/engine_core.rs",
                "content": "pub struct KvSlotPool {\n    pub capacity: usize,\n}\n\npub fn allocate_kv_slot(id: &str) -> usize {\n    id.len()\n}\n"
            }),
        )
        .expect("write tool");
        let deliv_created = tracker
            .check(w_res.deliverable_path.as_deref().unwrap(), true)
            .expect("created deliverable");
        assert_eq!(deliv_created["status"], "created");
        assert_eq!(deliv_created["path"], "src/engine_core.rs");

        // `edit` tool (line-trimmed indentation fallback!) + deliverable `changed`
        let e_res = tools::exec_edit_tool(
            &ws,
            &json!({
                "file_path": "src/engine_core.rs",
                "old_string": "  pub fn allocate_kv_slot(id: &str) -> usize {\n      id.len()\n  }",
                "new_string": "pub fn allocate_kv_slot(id: &str) -> usize {\n    id.len() + 1\n}"
            }),
        )
        .expect("edit tool");
        let deliv_changed = tracker
            .check(e_res.deliverable_path.as_deref().unwrap(), true)
            .expect("changed deliverable");
        assert_eq!(deliv_changed["status"], "changed");

        // `read` tool on workspace file + `@attached` file inside `.strata/attachments`
        let r_res = tools::exec_read_tool(&ws, &[], &json!({ "file_path": "src/engine_core.rs" }))
            .expect("read tool");
        assert!(r_res.text.contains("id.len() + 1"));

        let attach_dir = ws.join(".strata").join("attachments");
        fs::create_dir_all(&attach_dir).unwrap();
        fs::write(attach_dir.join("notes.txt"), "Attached context note 123").unwrap();
        let att_res =
            tools::exec_read_tool(&ws, &[], &json!({ "file_path": "@notes.txt" })).expect("read @");
        assert!(att_res.text.contains("Attached context note 123"));

        // `glob` and `grep`
        let glob_res =
            tools::exec_glob_tool(&ws, &json!({ "pattern": "**/*.rs" }), &[]).expect("glob");
        assert!(glob_res.text.contains("src/engine_core.rs"));

        let grep_res = tools::exec_grep_tool(
            &ws,
            &json!({ "pattern": "allocate_kv_slot", "glob": "*.rs", "context": 1 }),
            &[],
        )
        .expect("grep");
        assert!(grep_res.text.contains("src/engine_core.rs"));
        assert!(grep_res.text.contains("allocate_kv_slot"));

        // `bash` / `pwsh` shell execution & blocked-folder gate check
        let cancel = CancelToken::new();
        let sh_res = tools::exec_shell_tool(
            &ws,
            &json!({ "command": "echo POLYSTRATA_SHELL_OK" }),
            &cancel,
        )
        .await
        .expect("shell tool");
        assert!(sh_res.text.contains("POLYSTRATA_SHELL_OK"));

        let blocked_list = vec![secret_blocked.to_string_lossy().into_owned()];
        let gate_blocked = tools::evaluate_mode_gate(
            "bypass",
            "read",
            &json!({ "file_path": secret_blocked.join("keys.txt").to_string_lossy() }),
            &json!({}),
            false,
            &blocked_list,
            &ws,
        );
        assert!(matches!(gate_blocked, tools::GateDecision::Deny { .. }));

        claims.end(&ws, "req-1");

        // Cognitive Memory & gitignore-aware `workspace_search`
        fs::write(ws.join(".gitignore"), "ignored_build/\n").unwrap();
        fs::create_dir_all(ws.join("ignored_build")).unwrap();
        fs::write(
            ws.join("ignored_build/noise.rs"),
            "pub fn allocate_kv_slot_ignored() {}",
        )
        .unwrap();

        let mem = memory::MemoryManager::new(&data_dir);
        let ws_str = ws.to_string_lossy().into_owned();
        let mem_save = mem
            .execute_tool(
                "memory_remember",
                &json!({
                    "title": "KV Slot Header Convention",
                    "content": "Always send x-strata-session-id matching chat_id to pin persistent KV cache slots.",
                    "kind": "convention",
                    "scope": "workspace",
                    "cited_files": ["src/engine_core.rs"]
                }),
                &ws,
                &[],
            )
            .expect("memory_remember");
        assert!(mem_save.contains("Saved memory"));

        let mem_recall = mem
            .execute_tool(
                "memory_recall",
                &json!({ "query": "x-strata-session-id KV cache slots" }),
                &ws,
                &[],
            )
            .expect("memory_recall");
        assert!(mem_recall.contains("KV Slot Header Convention"));

        let (turn1_block, hits) = mem
            .recall_for_first_turn("How are KV cache slots pinned?", &ws_str, 2200)
            .expect("first-turn recall");
        assert!(!hits.is_empty());
        assert!(turn1_block.unwrap().contains("x-strata-session-id"));

        let ws_search = mem
            .execute_tool(
                "workspace_search",
                &json!({ "query": "KvSlotPool allocate_kv_slot" }),
                &ws,
                &[],
            )
            .expect("workspace_search");
        assert!(ws_search.contains("src/engine_core.rs"));
        assert!(
            !ws_search.contains("ignored_build"),
            "gitignore-excluded folder must not appear in workspace_search"
        );
    }

    // =========================================================================
    // 4. Full Multi-Turn `NativeAgentEngine::run_turn` SSE Integration Tests:
    //    - `x-strata-session-id` verification
    //    - Streaming `reasoning` + tool execution + Turn-2 `delta` answer
    //    - `manual` mode `approve()` gate
    //    - `stop()` per-chat cancellation isolation
    //    - `attach()` live & post-turn frame replay
    // =========================================================================

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> (String, Value) {
        let mut buf = Vec::with_capacity(8192);
        let mut header_end = None;
        let mut tmp = [0u8; 4096];
        while header_end.is_none() {
            let n = socket.read(&mut tmp).await.expect("read socket");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            header_end = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
        }
        let h_end = header_end.unwrap_or(buf.len());
        let headers_str = String::from_utf8_lossy(&buf[..h_end]).into_owned();
        let content_len = headers_str
            .lines()
            .find_map(|l| {
                let lower = l.to_ascii_lowercase();
                lower
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        while buf.len() < h_end + content_len {
            let n = socket.read(&mut tmp).await.expect("read body");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body_slice = &buf[h_end..buf.len().min(h_end + content_len)];
        let body_json = serde_json::from_slice::<Value>(body_slice).unwrap_or_else(|_| json!({}));
        (headers_str, body_json)
    }

    async fn write_sse_chunks(socket: &mut tokio::net::TcpStream, events: &[Value]) {
        let mut payload = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        );
        for ev in events {
            payload.push_str(&format!("data: {ev}\n\n"));
        }
        payload.push_str("data: [DONE]\n\n");
        let _ = socket.write_all(payload.as_bytes()).await;
        let _ = socket.shutdown().await;
    }

    #[tokio::test]
    async fn test_engine_multiturn_sse_session_header_manual_approve_attach_and_stop() {
        let tmp = TempDir::new().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let ws_dir = tmp.path().join("ws");
        fs::create_dir_all(&ws_dir).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock sse");
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}/v1");

        let seen_session_headers: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let headers_recorder = seen_session_headers.clone();

        // Spawn mock OpenAI SSE server handling multi-turn tool calls, manual approval test, and slow stream for stop()
        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let headers_recorder = headers_recorder.clone();
                tokio::spawn(async move {
                    let (headers, body) = read_http_request(&mut socket).await;
                    let sess_hdr = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.trim().eq_ignore_ascii_case("x-strata-session-id") {
                                Some(v.trim().to_string())
                            } else {
                                None
                            }
                        })
                        .unwrap_or_default();
                    headers_recorder.lock().push(sess_hdr.clone());

                    // Slow stream for `chat-stop-1` cancellation test
                    if sess_hdr == "chat-stop-1" {
                        let _ = socket
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Long thought...\"}}]}\n\n")
                            .await;
                        tokio::time::sleep(Duration::from_secs(10)).await;
                        return;
                    }

                    let msgs = body
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let has_tool_result = msgs
                        .iter()
                        .any(|m| m.get("role").and_then(Value::as_str) == Some("tool"));

                    if !has_tool_result {
                        // Step 1: stream `reasoning_content` + `write` tool call (also passing integer-like arg if needed)
                        let file_name = format!("hello_{sess_hdr}.txt");
                        let args_str = json!({
                            "file_path": file_name,
                            "content": format!("Generated by {sess_hdr}\nLine 2\n")
                        })
                        .to_string();
                        let mid = args_str.len() / 2;
                        let events = vec![
                            json!({
                                "choices": [{ "delta": { "reasoning_content": "Planning file write first. " } }]
                            }),
                            json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": "call_write_1",
                                            "type": "function",
                                            "function": { "name": "write", "arguments": &args_str[..mid] }
                                        }]
                                    }
                                }]
                            }),
                            json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "function": { "arguments": &args_str[mid..] }
                                        }]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": { "prompt_tokens": 120, "completion_tokens": 35 }
                            }),
                        ];
                        write_sse_chunks(&mut socket, &events).await;
                    } else {
                        // Step 2: inspect tool output and stream final `delta` response
                        let last_tool_out = msgs
                            .iter()
                            .rev()
                            .find(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
                            .and_then(|m| m.get("content"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let answer = format!("All done for {sess_hdr}! Tool reported: {last_tool_out}");
                        let events = vec![
                            json!({
                                "choices": [{ "delta": { "reasoning_content": "Verifying write output." } }]
                            }),
                            json!({
                                "choices": [{ "delta": { "content": &answer[..12] } }]
                            }),
                            json!({
                                "choices": [{ "delta": { "content": &answer[12..] }, "finish_reason": "stop" }],
                                "usage": { "prompt_tokens": 180, "completion_tokens": 28 }
                            }),
                        ];
                        write_sse_chunks(&mut socket, &events).await;
                    }
                });
            }
        });

        let engine = create_default_backend(data_dir, noop_hub());
        assert_eq!(engine.status()["state"], "ready");

        // --- A. Bypass multi-turn streaming reasoning + tool call + deliverable + Turn-2 answer + `attach()` replay ---
        let frames_bypass: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let fb_clone = frames_bypass.clone();
        let sink_bypass: AgentFrameSink = Arc::new(move |f| fb_clone.lock().push(f));

        let req_bypass = make_turn_request(
            "chat-bypass-1",
            "Write hello file",
            "bypass",
            ws_dir.clone(),
            base_url.clone(),
        );
        let done_val = engine
            .run_turn(req_bypass, sink_bypass, CancelToken::new())
            .await
            .expect("bypass turn");
        assert_eq!(done_val["type"], "done");
        assert_eq!(done_val["finishReason"], "stop");
        assert_eq!(done_val["tokensIn"], 300);
        assert_eq!(done_val["tokensOut"], 63);
        assert!(ws_dir.join("hello_chat-bypass-1.txt").is_file());

        // Verify `x-strata-session-id` header was sent on BOTH turns
        {
            let hdrs = seen_session_headers.lock();
            let count = hdrs.iter().filter(|h| h.as_str() == "chat-bypass-1").count();
            assert_eq!(count, 2, "both LLM turns must carry x-strata-session-id: chat-bypass-1");
        }

        // Verify emitted frames include `start`, `reasoning`, `agent-tool`, `deliverable`, `delta`, `done`
        {
            let captured = frames_bypass.lock();
            let types: Vec<&str> = captured
                .iter()
                .filter_map(|f| f.get("type").and_then(Value::as_str))
                .collect();
            assert!(types.contains(&"start"));
            assert!(types.contains(&"reasoning"));
            assert!(types.contains(&"agent-tool"));
            assert!(types.contains(&"deliverable"));
            assert!(types.contains(&"delta"));
            assert!(types.contains(&"done"));
        }

        // Verify `attach()` replays the buffered frames cleanly!
        let replayed: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let rep_clone = replayed.clone();
        let attach_fut = engine
            .attach(
                "chat-bypass-1",
                Some("req-chat-bypass-1"),
                Arc::new(move |f| rep_clone.lock().push(f)),
                CancelToken::new(),
            )
            .expect("attach should find recent turn buffer");
        attach_fut.await;
        assert!(
            replayed
                .lock()
                .iter()
                .any(|f| f.get("type").and_then(Value::as_str) == Some("done")),
            "attach() must replay frames through done"
        );

        // --- B. `manual` mode `approve()` gate test ---
        let frames_manual: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let fm_clone = frames_manual.clone();
        let approval_notify = Arc::new(tokio::sync::Notify::new());
        let approval_notify_sink = approval_notify.clone();

        let sink_manual: AgentFrameSink = Arc::new(move |f| {
            if f.get("type").and_then(Value::as_str) == Some("approval-request") {
                approval_notify_sink.notify_waiters();
            }
            fm_clone.lock().push(f);
        });

        let engine_manual = engine.clone();
        let req_manual = make_turn_request(
            "chat-manual-1",
            "Write hello file with approval",
            "manual",
            ws_dir.clone(),
            base_url.clone(),
        );
        let manual_handle = tokio::spawn(async move {
            engine_manual
                .run_turn(req_manual, sink_manual, CancelToken::new())
                .await
        });

        // Wait until `approval-request` arrives and verify file has NOT been written before approval!
        tokio::time::timeout(Duration::from_secs(5), approval_notify.notified())
            .await
            .expect("approval-request emitted");
        assert!(
            !Path::new(&ws_dir.join("hello_chat-manual-1.txt")).exists(),
            "mutating tool must NOT execute before user approval in manual mode"
        );
        let pending = engine.pending_for("chat-manual-1");
        assert_eq!(pending.len(), 1);
        let call_id = pending[0]["callId"].as_str().unwrap().to_string();

        // Approve and verify turn completes and writes the file
        engine
            .approve("chat-manual-1", &call_id, "approve")
            .expect("approve succeeds");
        let manual_done = manual_handle.await.unwrap().expect("manual turn finished");
        assert_eq!(manual_done["finishReason"], "stop");
        assert!(ws_dir.join("hello_chat-manual-1.txt").is_file());

        // --- C. Per-chat `stop()` cancellation isolation test ---
        let engine_stop_1 = engine.clone();
        let req_stop_1 = make_turn_request(
            "chat-stop-1",
            "Slow task to stop",
            "bypass",
            ws_dir.clone(),
            base_url.clone(),
        );
        let started_notify = Arc::new(tokio::sync::Notify::new());
        let sn_clone = started_notify.clone();
        let stop_frames: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sf_clone = stop_frames.clone();
        let stop_task = tokio::spawn(async move {
            engine_stop_1
                .run_turn(
                    req_stop_1,
                    Arc::new(move |f| {
                        if f.get("type").and_then(Value::as_str) == Some("reasoning") {
                            sn_clone.notify_waiters();
                        }
                        sf_clone.lock().push(f);
                    }),
                    CancelToken::new(),
                )
                .await
        });

        tokio::time::timeout(Duration::from_secs(5), started_notify.notified())
            .await
            .expect("slow turn started streaming");
        assert!(engine.is_running("chat-stop-1"));

        // Run a second concurrent chat (`chat-keep-2`) and cancel ONLY `chat-stop-1`
        let engine_keep_2 = engine.clone();
        let req_keep_2 = make_turn_request(
            "chat-keep-2",
            "Fast concurrent chat",
            "bypass",
            ws_dir.clone(),
            base_url.clone(),
        );
        let keep_task = tokio::spawn(async move {
            engine_keep_2
                .run_turn(req_keep_2, Arc::new(|_| {}), CancelToken::new())
                .await
        });

        let stop_res = engine.stop("chat-stop-1").await.expect("stop chat-stop-1");
        assert_eq!(stop_res["stopped"], true);
        let stopped_done = stop_task.await.unwrap().expect("stopped turn exits cleanly");
        assert_eq!(stopped_done["cancelled"], true);
        assert_eq!(stopped_done["finishReason"], "aborted");
        assert!(!engine.is_running("chat-stop-1"));

        let keep_done = keep_task.await.unwrap().expect("chat-keep-2 unaffected");
        assert_eq!(keep_done["finishReason"], "stop");
        assert!(ws_dir.join("hello_chat-keep-2.txt").is_file());

        engine.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn test_inline_tool_recovery_ask_user_plan_goal_compact_and_web_ssrf() {
        let tmp = TempDir::new().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let ws_dir = tmp.path().join("ws");
        fs::create_dir_all(&ws_dir).unwrap();
        fs::write(ws_dir.join("target.txt"), "Line1\nLine2\nLine3\n").unwrap();

        // 1. Verify `web.rs` SSRF guard blocks loopback, RFC1918 private IPs, and cloud metadata IPs,
        //    plus HTML-to-Markdown stripping removes `<script>` and `<style>` cleanly.
        let web_client = web::WebClient::new();
        for forbidden_url in [
            "http://127.0.0.1:8080/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal",
        ] {
            let err = web_client.fetch_url(forbidden_url, None).await.unwrap_err();
            assert!(
                format!("{err:#}").to_lowercase().contains("non-public")
                    || format!("{err:#}").to_lowercase().contains("loopback")
                    || format!("{err:#}").to_lowercase().contains("blocked"),
                "SSRF guard must block {forbidden_url}, got: {err:#}"
            );
        }
        let (title, md) = web::html_to_readable_markdown(
            "<html><head><title>Strata Docs</title><style>.x{color:red}</style></head><body><h1>Architecture</h1><script>alert(1)</script><p>Fast native <a href=\"https://example.com\">Rust</a> engine.</p></body></html>",
        );
        assert_eq!(title.as_deref(), Some("Strata Docs"));
        assert!(md.contains("# Architecture"));
        assert!(md.contains("[Rust](https://example.com)"));
        assert!(!md.contains("alert(1)"));

        // 2. Mock server testing:
        //    - Step 1: Model tries undeclared `[TOOL_CALLS]workflow[ARGS]{"steps":[]}` -> engine sends recovery nudge!
        //    - Step 2: Model emits `[THINK]Recovering[/THINK][TOOL_CALLS]read[ARGS]{"file_path":"target.txt","limit":"2"}` (string `"2"` coerced to integer `2`!)
        //    - Step 3: Model calls `ask_user` -> turn suspends emitting `user-question`, resumed via `answer_question()`!
        //    - Step 4: Model outputs numbered `/plan` steps -> `plan` frame emitted & `plan_control` (`approve`/`edit`/`reject`) works!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}/v1");

        let step_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sc_server = step_counter.clone();
        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let sc_server = sc_server.clone();
                tokio::spawn(async move {
                    let (_headers, _body) = read_http_request(&mut socket).await;
                    let idx = sc_server.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let reply_content = match idx {
                        0 => "[TOOL_CALLS]workflow[ARGS]{\"name\":\"bad\"}".to_string(),
                        1 => "[THINK]Using read instead[/THINK][TOOL_CALLS]read[ARGS]{\"file_path\":\"target.txt\",\"limit\":\"2\"}".to_string(),
                        2 => "[TOOL_CALLS]ask_user[ARGS]{\"questions\":[{\"id\":\"q_arch\",\"question\":\"Which target?\",\"options\":[{\"label\":\"CUDA\"},{\"label\":\"ROCm\"}]}]}".to_string(),
                        _ => "Here is the plan:\n\n## Kernel Migration Plan\n1. Inspect existing shaders — read kernel headers\n2. Implement Rust harness — wire AgentBackend\n3. Run offline tests — verify zero warnings".to_string(),
                    };
                    let events = vec![json!({
                        "choices": [{
                            "delta": { "content": reply_content },
                            "finish_reason": "stop"
                        }]
                    })];
                    write_sse_chunks(&mut socket, &events).await;
                });
            }
        });

        let engine = create_default_backend(data_dir, noop_hub());

        let q_notify = Arc::new(tokio::sync::Notify::new());
        let q_notify_sink = q_notify.clone();
        let question_call_id: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        let q_id_sink = question_call_id.clone();
        let frames_plan: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let fp_sink = frames_plan.clone();

        let engine_turn = engine.clone();
        let req_plan = make_turn_request(
            "chat-plan-flow",
            "/plan Migrate shaders",
            "plan",
            ws_dir.clone(),
            base_url.clone(),
        );
        let turn_handle = tokio::spawn(async move {
            engine_turn
                .run_turn(
                    req_plan,
                    Arc::new(move |f| {
                        if f.get("type").and_then(Value::as_str) == Some("user-question") {
                            if let Some(cid) = f.get("callId").and_then(Value::as_str) {
                                *q_id_sink.lock() = cid.to_string();
                                q_notify_sink.notify_waiters();
                            }
                        }
                        fp_sink.lock().push(f);
                    }),
                    CancelToken::new(),
                )
                .await
        });

        tokio::time::timeout(Duration::from_secs(5), q_notify.notified())
            .await
            .expect("user-question frame emitted");
        let q_cid = question_call_id.lock().clone();
        engine
            .answer_question(
                "chat-plan-flow",
                &q_cid,
                json!([{ "id": "q_arch", "selected": ["ROCm"] }]),
                false,
            )
            .expect("answer_question succeeds");

        let plan_done = turn_handle.await.unwrap().expect("plan turn finishes");
        assert_eq!(plan_done["finishReason"], "stop");
        assert_eq!(step_counter.load(std::sync::atomic::Ordering::SeqCst), 4);

        // Verify `/plan` state & `plan_control` (`edit`, `approve`, `reject`)
        let saved_plan = engine.plan_state("chat-plan-flow");
        assert_eq!(saved_plan["title"], "Kernel Migration Plan");
        assert_eq!(saved_plan["steps"].as_array().unwrap().len(), 3);

        let approved_plan = engine
            .plan_control("chat-plan-flow", None, "approve", None, None)
            .expect("approve plan");
        assert_eq!(approved_plan["plan"]["state"], "approved");
        assert!(approved_plan["prompt"]
            .as_str()
            .unwrap()
            .contains("Kernel Migration Plan"));

        // Verify `goal_control` & `queue_message` / `take_queue` / `/compact`
        let g_started = engine
            .goal_control("chat-plan-flow", "resume", Some("Ship native Rust runtime"))
            .expect("start goal");
        assert_eq!(g_started["goal"]["status"], "active");
        let g_paused = engine
            .goal_control("chat-plan-flow", "pause", None)
            .expect("pause goal");
        assert_eq!(g_paused["goal"]["status"], "paused");

        let q_added = engine
            .queue_message("chat-plan-flow", "Check Windows cfg blocks too")
            .expect("queue message");
        let q_id = q_added["item"]["id"].as_str().unwrap().to_string();
        assert_eq!(
            engine.take_queue("chat-plan-flow", false)["items"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        engine
            .cancel_queued("chat-plan-flow", &q_id)
            .expect("cancel queued");
        assert!(engine.take_queue("chat-plan-flow", true)["items"]
            .as_array()
            .unwrap()
            .is_empty());

        let compact_req = make_turn_request(
            "chat-plan-flow",
            "/compact",
            "manual",
            ws_dir,
            base_url,
        );
        let compact_done = engine
            .run_turn(compact_req, Arc::new(|_| {}), CancelToken::new())
            .await
            .expect("/compact succeeds");
        assert_eq!(compact_done["finishReason"], "stop");

        engine.forget("chat-plan-flow");
        assert!(engine.plan_state("chat-plan-flow").is_null());
        assert!(engine.goal_state("chat-plan-flow").unwrap().is_null());

        engine.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn test_subagent_token_summarization_pruning_slot_serialization_and_cleanup() {
        let tmp = TempDir::new().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let ws_dir = tmp.path().join("ws");
        fs::create_dir_all(&ws_dir).unwrap();

        // Create large regulatory reference files so reading several files crosses the subagent threshold
        for idx in 0..4 {
            let mut body = format!("REGULATOR_DOC_{idx}_MARKER = VERIFIED_NORM_{idx}_OK\n");
            for line_i in 0..220 {
                body.push_str(&format!(
                    "Article {idx}.{line_i}: Normative provision text with compliance clause and paragraph details.\n"
                ));
            }
            fs::write(ws_dir.join(format!("norm_{idx}.txt")), body).unwrap();
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}/v1");

        let active_inflight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_inflight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let summary_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed_sub_msg_counts: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let sub_step_counts: Arc<Mutex< std::collections::HashMap<String, usize> >> =
            Arc::new(Mutex::new(std::collections::HashMap::new()));
        let parent_steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let ai_srv = active_inflight.clone();
        let mi_srv = max_inflight.clone();
        let sc_srv = summary_calls.clone();
        let obs_srv = observed_sub_msg_counts.clone();
        let ssc_srv = sub_step_counts.clone();
        let ps_srv = parent_steps.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let ai = ai_srv.clone();
                let mi = mi_srv.clone();
                let sc = sc_srv.clone();
                let obs = obs_srv.clone();
                let ssc = ssc_srv.clone();
                let ps = ps_srv.clone();

                tokio::spawn(async move {
                    let cur = ai.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    mi.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(15)).await;

                    let (headers, payload) = read_http_request(&mut socket).await;
                    let session_hdr = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.eq_ignore_ascii_case("x-strata-session-id") {
                                Some(v.trim().to_string())
                            } else {
                                None
                            }
                        })
                        .unwrap_or_default();
                    let msgs = payload
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();

                    let events = if session_hdr.ends_with(":sum") {
                        sc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        vec![json!({
                            "choices": [{
                                "delta": {
                                    "content": "- Objective: Verify regulatory files.\n- Findings: Verified earlier norm markers.\n- Checked: norm_0.txt, norm_1.txt, norm_2.txt."
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 600, "completion_tokens": 42 }
                        })]
                    } else if session_hdr.contains(":sub:") {
                        obs.lock().push(msgs.len());
                        let step_n = {
                            let mut map = ssc.lock();
                            let e = map.entry(session_hdr.clone()).or_insert(0);
                            let cur_n = *e;
                            *e += 1;
                            cur_n
                        };
                        if step_n < 4 {
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "reasoning_content": "Inspecting next regulatory document in sequence. ".repeat(12),
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": format!("sub_tc_{step_n}"),
                                            "type": "function",
                                            "function": {
                                                "name": "read",
                                                "arguments": format!("{{\"file_path\":\"norm_{step_n}.txt\"}}")
                                            }
                                        }]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": { "prompt_tokens": 1800, "completion_tokens": 64 }
                            })]
                        } else if step_n == 4 {
                            // Verify `context_recall` retrieves verbatim archived marker from RAM-RAG after pruning!
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": "sub_tc_recall",
                                            "type": "function",
                                            "function": {
                                                "name": "context_recall",
                                                "arguments": "{\"query\":\"VERIFIED_NORM_0_OK\"}"
                                            }
                                        }]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": { "prompt_tokens": 1400, "completion_tokens": 30 }
                            })]
                        } else {
                            let last_tool = msgs
                                .last()
                                .and_then(|m| m.get("content"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let recalled_ok = last_tool.contains("VERIFIED_NORM_0_OK");
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "content": format!("All 4 norms verified (recalled_norm_0={recalled_ok}).")
                                    },
                                    "finish_reason": "stop"
                                }],
                                "usage": { "prompt_tokens": 1500, "completion_tokens": 25 }
                            })]
                        }
                    } else {
                        let p_idx = ps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if p_idx == 0 {
                            // Parent fans out 2 subagents in one step on a 1-slot local GPU
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_sub_bcb",
                                                "type": "function",
                                                "function": {
                                                    "name": "subagent",
                                                    "arguments": "{\"description\":\"Verify BCB normative references\",\"prompt\":\"Check norm_0..norm_3 for BCB.\"}"
                                                }
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_sub_cvm",
                                                "type": "function",
                                                "function": {
                                                    "name": "subagent",
                                                    "arguments": "{\"description\":\"Verify CVM normative references\",\"prompt\":\"Check norm_0..norm_3 for CVM.\"}"
                                                }
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls"
                                }]
                            })]
                        } else {
                            let combined_tools: String = msgs
                                .iter()
                                .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
                                .filter_map(|m| m.get("content").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("\n");
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "content": format!("Completed regulator verification:\n{combined_tools}")
                                    },
                                    "finish_reason": "stop"
                                }]
                            })]
                        }
                    };

                    write_sse_chunks(&mut socket, &events).await;
                    ai.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
        });

        let hub_events: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let he_clone = hub_events.clone();
        let engine = create_default_backend(
            data_dir.clone(),
            Arc::new(move |ev, payload| {
                he_clone.lock().push((ev.to_string(), payload));
            }),
        );

        let mut req = make_turn_request(
            "chat-subagent-sum",
            "Verify BCB and CVM normative references with helpers",
            "manual",
            ws_dir,
            base_url,
        );
        // Simulate single-slot local GPU (`slots = 1`) and a tight subagent summarization threshold (`2_400` tokens)
        req.endpoint.slots = 1;
        req.helper_limit_ms = 0; // Off (no artificial cutoff)
        req.compaction_settings = json!({
            "ramRag": { "enabled": true, "activeTokens": 24000 },
            "subagentThresholdTokens": 2400,
        });

        let collected_frames: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cf_sink = collected_frames.clone();
        let done = engine
            .run_turn(
                req,
                Arc::new(move |f| cf_sink.lock().push(f)),
                CancelToken::new(),
            )
            .await
            .expect("parent turn with summarized subagents succeeds");

        assert_eq!(done["finishReason"], "stop");

        // 1. Single-slot GPU (`slots = 1`) must never have >1 concurrent LLM stream in-flight
        assert_eq!(
            max_inflight.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "slots=1 must serialize subagent GPU requests to prevent KV cache thrashing"
        );

        // 2. LLM token summarization must have triggered for the subagents and pruned `sub_messages`
        assert!(
            summary_calls.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "expected LLM summarization calls for both subagents, got {}",
            summary_calls.load(std::sync::atomic::Ordering::SeqCst)
        );
        let max_msg_len = observed_sub_msg_counts
            .lock()
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        assert!(
            max_msg_len <= 9,
            "subagent message list must be physically pruned by summarization (max len was {max_msg_len}, unpruned 5 tool steps would be 12)"
        );

        // 3. `context_recall` inside subagents must still retrieve archived verbatim chunks after pruning
        let frames = collected_frames.lock().clone();
        let final_deltas: String = frames
            .iter()
            .filter(|f| f.get("type").and_then(Value::as_str) == Some("delta"))
            .filter_map(|f| f.get("text").and_then(Value::as_str))
            .collect();
        assert!(
            final_deltas.contains("recalled_norm_0=true"),
            "subagent must recall archived chunk verbatim after summarization, got: {final_deltas}"
        );

        // 4. UI `agent` frames must NEVER sit in `status == "queued"` (up to 8 subagents enter `"working"` immediately!)
        assert!(
            !frames.iter().any(|f| {
                f.get("type").and_then(Value::as_str) == Some("agent")
                    && f.get("agent")
                        .and_then(|a| a.get("status"))
                        .and_then(Value::as_str)
                        == Some("queued")
            }),
            "subagents up to MAX_PARALLEL_SUBAGENTS=8 must start in status='working' immediately, never 'queued'"
        );
        let completed_agents: Vec<Value> = frames
            .iter()
            .filter(|f| f.get("type").and_then(Value::as_str) == Some("agent"))
            .filter_map(|f| f.get("agent").cloned())
            .filter(|a| a.get("status").and_then(Value::as_str) == Some("completed"))
            .collect();
        assert_eq!(completed_agents.len(), 2);
        for a in &completed_agents {
            assert!(a["compactions"].as_u64().unwrap_or(0) >= 1);
            assert!(!a["steps"].as_array().unwrap().is_empty());
            assert!(!a["replies"].as_array().unwrap().is_empty());
            assert!(a["tokens"].as_u64().unwrap_or(0) < 5_000);
        }

        // 5. Temporary subagent RAM-RAG SQLite files must be cleaned up on completion
        let rag_dir = data_dir.join("agent").join("ram-rag");
        let sqlite_files: Vec<_> = fs::read_dir(&rag_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".sqlite"))
            .collect();
        assert!(
            sqlite_files.len() <= 1,
            "subagent temporary .sqlite archives must be deleted after completion, found: {sqlite_files:?}"
        );

        engine.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn test_four_parallel_subagents_mixed_with_todo_write_run_simultaneously() {
        let tmp = TempDir::new().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let ws_dir = tmp.path().join("ws");
        fs::create_dir_all(&ws_dir).unwrap();
        for name in ["cvm.txt", "bcb.txt", "ans.txt", "cfc.txt"] {
            fs::write(ws_dir.join(name), format!("Verified {name} OK\n")).unwrap();
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}/v1");

        let active_inflight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_inflight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let parent_steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let ai_srv = active_inflight.clone();
        let mi_srv = max_inflight.clone();
        let ps_srv = parent_steps.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let ai = ai_srv.clone();
                let mi = mi_srv.clone();
                let ps = ps_srv.clone();
                tokio::spawn(async move {
                    let (headers, body) = read_http_request(&mut socket).await;
                    let cur = ai.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    mi.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);

                    let is_sub = headers.to_ascii_lowercase().contains(":sub:hlp-");
                    let msgs = body
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();

                    let events = if is_sub {
                        // Hold stream open for 80ms so all 4 parallel subagents overlap simultaneously!
                        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                        let has_tool = msgs
                            .iter()
                            .any(|m| m.get("role").and_then(Value::as_str) == Some("tool"));
                        if !has_tool {
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "r1",
                                                "type": "function",
                                                "function": {
                                                    "name": "read",
                                                    "arguments": "{\"file_path\":\"cvm.txt\"}"
                                                }
                                            },
                                            {
                                                "index": 1,
                                                "id": "r2",
                                                "type": "function",
                                                "function": {
                                                    "name": "read",
                                                    "arguments": "{\"file_path\":\"bcb.txt\"}"
                                                }
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": { "prompt_tokens": 500, "completion_tokens": 20 }
                            })]
                        } else {
                            vec![json!({
                                "choices": [{
                                    "delta": { "content": "Audit complete." },
                                    "finish_reason": "stop"
                                }],
                                "usage": { "prompt_tokens": 600, "completion_tokens": 10 }
                            })]
                        }
                    } else {
                        let p_idx = ps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if p_idx == 0 {
                            // Mixed batch: `todo_write` + 4 `subagent` calls in the same assistant step!
                            vec![json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_todo",
                                                "type": "function",
                                                "function": {
                                                    "name": "todo_write",
                                                    "arguments": "{\"todos\":[{\"id\":\"1\",\"content\":\"Audit norms\",\"status\":\"in_progress\"}]}"
                                                }
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_s1",
                                                "type": "function",
                                                "function": {
                                                    "name": "subagent",
                                                    "arguments": "{\"description\":\"Audita normas da CVM\",\"prompt\":\"Audit CVM\"}"
                                                }
                                            },
                                            {
                                                "index": 2,
                                                "id": "call_s2",
                                                "type": "function",
                                                "function": {
                                                    "name": "subagent",
                                                    "arguments": "{\"description\":\"Audita normas do BCB\",\"prompt\":\"Audit BCB\"}"
                                                }
                                            },
                                            {
                                                "index": 3,
                                                "id": "call_s3",
                                                "type": "function",
                                                "function": {
                                                    "name": "subagent",
                                                    "arguments": "{\"description\":\"Audita normas ANS e PREVIC\",\"prompt\":\"Audit ANS\"}"
                                                }
                                            },
                                            {
                                                "index": 4,
                                                "id": "call_s4",
                                                "type": "function",
                                                "function": {
                                                    "name": "subagent",
                                                    "arguments": "{\"description\":\"Audita CFC e societárias\",\"prompt\":\"Audit CFC\"}"
                                                }
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls"
                                }]
                            })]
                        } else {
                            vec![json!({
                                "choices": [{
                                    "delta": { "content": "All 4 regulatory audits finished in parallel." },
                                    "finish_reason": "stop"
                                }]
                            })]
                        }
                    };

                    write_sse_chunks(&mut socket, &events).await;
                    ai.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
        });

        let engine = create_default_backend(data_dir, Arc::new(|_, _| {}));
        let mut req = make_turn_request(
            "chat-4-parallel",
            "Audit CVM, BCB, ANS and CFC in parallel",
            "manual",
            ws_dir,
            base_url,
        );
        req.endpoint.slots = 4;

        let frames: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let f_sink = frames.clone();
        let done = engine
            .run_turn(
                req,
                Arc::new(move |f| f_sink.lock().push(f)),
                CancelToken::new(),
            )
            .await
            .expect("4 parallel subagents mixed with todo_write must succeed");

        assert_eq!(done["finishReason"], "stop");
        assert_eq!(
            max_inflight.load(std::sync::atomic::Ordering::SeqCst),
            4,
            "all 4 subagents must execute concurrently in parallel when slots = 4"
        );
        let all_frames = frames.lock().clone();
        assert!(
            !all_frames.iter().any(|f| {
                f.get("type").and_then(Value::as_str) == Some("agent")
                    && f.get("agent")
                        .and_then(|a| a.get("status"))
                        .and_then(Value::as_str)
                        == Some("queued")
            }),
            "none of the 4 subagents should ever be queued"
        );

        engine.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn test_tool_usage_preserves_prefix_cache_and_reports_true_decode_tps() {
        // 1. Verify `strip_stale_reasoning` strips prior-turn reasoning strictly BEFORE the last
        //    human `user` turn while leaving active tool-loop `reasoning_content` untouched!
        let mut msgs = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "Turn 1 question" }),
            json!({
                "role": "assistant",
                "content": "Turn 1 answer",
                "reasoning_content": "old turn 1 thought that MUST be stripped"
            }),
            json!({ "role": "user", "content": "Turn 2 tool loop question" }),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "step 1 active tool thought MUST stay intact for KV prefix cache",
                "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "read", "arguments": "{}" } }]
            }),
            json!({ "role": "tool", "tool_call_id": "c1", "name": "read", "content": "file data" }),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "step 2 active tool thought MUST also stay intact",
                "tool_calls": [{ "id": "c2", "type": "function", "function": { "name": "grep", "arguments": "{}" } }]
            }),
            json!({ "role": "tool", "tool_call_id": "c2", "name": "grep", "content": "match" }),
        ];
        ram_rag::strip_stale_reasoning(&mut msgs);
        assert!(
            msgs[2].get("reasoning_content").is_none(),
            "prior-turn reasoning before last user turn must be stripped"
        );
        assert_eq!(
            msgs[4]["reasoning_content"],
            "step 1 active tool thought MUST stay intact for KV prefix cache",
            "step 1 reasoning in active tool loop must NOT be stripped"
        );
        assert_eq!(
            msgs[6]["reasoning_content"],
            "step 2 active tool thought MUST also stay intact",
            "step 2 reasoning in active tool loop must NOT be stripped"
        );

        // 2. Verify progressive local tool loading (`light_tools = true`), auto-activation of a
        //    deferred tool (`todo_write` in `planning` group) with zero `tool-fix` retries, and
        //    true decode `tps` (`58.0 tok/s`) unaffected by slow `bash` tool execution latency!
        let tmp = TempDir::new().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let ws_dir = tmp.path().join("workspace");
        fs::create_dir_all(&ws_dir).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}/v1");

        let step_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sc_srv = step_counter.clone();
        let step1_tool_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let tc1_srv = step1_tool_count.clone();
        let step2_has_todo = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let td2_srv = step2_has_todo.clone();
        let step2_preserved_step1_reasoning = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let pr2_srv = step2_preserved_step1_reasoning.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let sc = sc_srv.clone();
                let tc1 = tc1_srv.clone();
                let td2 = td2_srv.clone();
                let pr2 = pr2_srv.clone();
                tokio::spawn(async move {
                    let (_, req_json) = read_http_request(&mut socket).await;
                    let idx = sc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let tools_arr = req_json
                        .get("tools")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let msgs_arr = req_json
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();

                    let events = if idx == 0 {
                        tc1.store(tools_arr.len(), std::sync::atomic::Ordering::SeqCst);
                        // Step 1 decodes 58 tokens in 1,000 ms (58.0 tok/s) and calls BOTH `bash`
                        // (sleeping 0.35s to simulate slow tool I/O) AND deferred `todo_write`!
                        vec![
                            json!({
                                "choices": [{
                                    "delta": { "reasoning_content": "Planning shell check." },
                                    "finish_reason": Value::Null
                                }]
                            }),
                            json!({
                                "choices": [],
                                "timings": {
                                    "predicted_n": 30,
                                    "predicted_ms": 500.0,
                                    "predicted_per_second": 60.0
                                }
                            }),
                            json!({
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_todo_deferred",
                                                "type": "function",
                                                "function": {
                                                    "name": "todo_write",
                                                    "arguments": "{\"todos\":[{\"id\":\"1\",\"content\":\"Run shell check\",\"status\":\"in_progress\"}]}"
                                                }
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_slow_bash",
                                                "type": "function",
                                                "function": {
                                                    "name": "bash",
                                                    "arguments": "{\"command\":\"sleep 0.35 && echo FAST_DECODE\"}"
                                                }
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls"
                                }]
                            }),
                            json!({
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 1200,
                                    "completion_tokens": 58,
                                    "prompt_tokens_details": { "cached_tokens": 1000 }
                                },
                                "timings": {
                                    "prompt_n": 1200,
                                    "cache_n": 1000,
                                    "prompt_ms": 50.0,
                                    "predicted_n": 58,
                                    "predicted_ms": 1000.0
                                }
                            }),
                        ]
                    } else {
                        let has_todo = tools_arr.iter().any(|t| {
                            t.get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                == Some("todo_write")
                        });
                        td2.store(has_todo, std::sync::atomic::Ordering::SeqCst);
                        let kept_r1 = msgs_arr.iter().any(|m| {
                            m.get("role").and_then(Value::as_str) == Some("assistant")
                                && m.get("reasoning_content").and_then(Value::as_str)
                                    == Some("Planning shell check.")
                        });
                        pr2.store(kept_r1, std::sync::atomic::Ordering::SeqCst);

                        // Step 2 decodes 58 tokens in 1,000 ms (58.0 tok/s) -> total 116 tokens in 2,000 ms = 58.0 tok/s!
                        vec![
                            json!({
                                "choices": [{
                                    "delta": { "content": "Shell check finished cleanly." },
                                    "finish_reason": "stop"
                                }]
                            }),
                            json!({
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 1320,
                                    "completion_tokens": 58,
                                    "prompt_tokens_details": { "cached_tokens": 1258 }
                                },
                                "timings": {
                                    "prompt_n": 1320,
                                    "cache_n": 1258,
                                    "prompt_ms": 15.0,
                                    "predicted_n": 58,
                                    "predicted_ms": 1000.0,
                                    "predicted_per_second": 58.0
                                }
                            }),
                        ]
                    };
                    write_sse_chunks(&mut socket, &events).await;
                });
            }
        });

        let engine = create_default_backend(data_dir, Arc::new(|_, _| {}));
        let mut req = make_turn_request(
            "chat-fast-tool-tps",
            "Run shell check and track todo",
            "manual",
            ws_dir,
            base_url,
        );
        req.light_tools = true;
        // Pre-approve or use bypass so `bash` runs immediately with its 350ms sleep
        req.mode = "bypass".to_string();
        req.attached_files = vec!["dummy.txt".to_string()]; // non-pure-light so workspace+web seed is used

        let frames: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let f_sink = frames.clone();
        let done = engine
            .run_turn(
                req,
                Arc::new(move |f| f_sink.lock().push(f)),
                CancelToken::new(),
            )
            .await
            .expect("fast tool turn must succeed");

        assert_eq!(done["finishReason"], "stop");
        assert_eq!(
            step_counter.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "deferred `todo_write` must execute directly on Step 1 without any extra tool-fix retry"
        );
        let initial_tools = step1_tool_count.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            initial_tools <= 15,
            "progressive local tool exposure must keep initial schema count lean (got {initial_tools})"
        );
        assert!(
            step2_has_todo.load(std::sync::atomic::Ordering::SeqCst),
            "calling `todo_write` must monotonically activate `planning` for Step 2"
        );
        assert!(
            step2_preserved_step1_reasoning.load(std::sync::atomic::Ordering::SeqCst),
            "Step 1 `reasoning_content` must remain intact on Step 2 to preserve KV/Mamba-2 prefix cache"
        );

        let reported_done_tps = done["tps"].as_f64().expect("done.tps must be reported");
        assert!(
            (reported_done_tps - 58.0).abs() < 0.5,
            "done.tps must equal true engine decode speed (~58.0 tok/s), never diluted by tool sleep (got {reported_done_tps})"
        );

        let all_frames = frames.lock().clone();
        assert!(
            all_frames.iter().any(|f| {
                f.get("type").and_then(Value::as_str) == Some("stats")
                    && f.get("tps").and_then(Value::as_f64).unwrap_or(0.0) >= 55.0
            }),
            "live `stats` frames must stream real decode tok/s during tool turns"
        );

        engine.shutdown().await;
        server_task.abort();
    }
}
