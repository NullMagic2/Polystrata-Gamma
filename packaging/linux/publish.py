"""Publish a single stable release once all three distribution packages pass."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from distro_packages import TARGETS, VERSION, checksums, digest, filename

packages = Path(sys.argv[1])
sums = packages / "SHA256SUMS"
if sums.read_text() != checksums(packages):
    raise ValueError("Package checksums do not match the tested installers")
assets = [packages / filename(target) for target in TARGETS]
expected = {asset.name: "sha256:" + digest(asset) for asset in assets}
os.environ["GH_REPO"] = os.environ["GITHUB_REPOSITORY"]
commit = os.environ["GITHUB_SHA"]
tag = "v" + VERSION.replace("+", "-")
revision = VERSION.rsplit("-", 1)[1]
title = f"Polystrata-γ · Revision {revision} for Ubuntu, Linux Mint and Debian"
rows = "\n".join(f"| {name} | `{filename(target)}` |" for target, name in TARGETS.items())
notes = f"""Choose **one** installer for your amd64 desktop.

| Distribution | File under Assets |
| --- | --- |
{rows}

## What’s new in revision {revision}

- **Accept Any File Type in Chat Attachments (DOCX, SDLPPX, XLSX, PPTX, PSD, Archives & Binaries up to 100 MB)**:
  - Removes the restrictive file-dialog `accept` filter in `ComposerControls.tsx` and routes non-vision, non-inline files (Office `.docx`/`.xlsx`/`.pptx`, Trados `.sdlppx`/`.sdlxliff`/`.tmx`/`.tbx`, Photoshop `.psd`/`.psb`, archives, large text files, and arbitrary binaries) through `/api/chat/upload?asFile=1` into `<chatFolder>/.strata/attachments/` via `@path`, including deferred upload when attached on the welcome screen and server unstaging when a chip is removed.
  - Raises upload and native drag-and-drop limits to **100 MB** (`chat-uploads.mjs`, `native-drop.mjs`, `index.mjs`), accepts Photoshop and non-vision raster MIME types cleanly as file attachments, and updates the drop-zone subtitle across all 11 locale files.
- **NemoChonk Native Tool-Calling Reliability Fixes (`frontend.py` & `tool-loading.mjs`)**:
  - Repairs unbracketed comma-separated array items inside `[TOOL_CALLS]name[ARGS]{{...}}` (e.g. `{{"queries": "q1", "q2"}}` → `{{"queries": ["q1", "q2"]}}`) and trailing commas before `}}` via a `JSONDecoder(strict=False).raw_decode` fallback (`_nemo_repair_object_json`), preventing raw tool calls from leaking into chat replies while leaving valid JSON untouched.
  - Repairs stray closing quotes immediately after JSON scalar literals (e.g. `{{"chunk_id": 290"}}` → `{{"chunk_id": 290}}`) before `,`/`]`/`}}` so a single stray quote no longer flips the scanner into string mode and swallows subsequent parallel `[TOOL_CALLS]` invocations.
  - Strips optional `[CALL_ID]...` suffixes before `[ARGS]` (Mistral v15 token 33) and preserves `[THINK]...[/THINK]` reasoning in the text-only GGUF `_nemo_tool_prompt` fallback.
  - Prevents `projectTools()` in `app/host/server/agent/tool-loading.mjs` from reverting to `light` mode after RAM-RAG compaction checkpoints (`ram-rag-checkpoint` / `compaction`) and keeps previously used tool groups exposed so tools like `read` do not vanish mid-session.
- **Delete Any User–AI Interaction in Chat (`trash` button)**:
  - Adds a compact trashcan icon on both user and assistant messages ([Chat.tsx](app/host/src/screens/Chat.tsx)) so you can remove any user–AI exchange from the start, middle, or end of a conversation without disturbing surrounding turns.
  - Updates token totals, cleans up orphaned chat photos, and drops the server's Harness session (`/api/agent/chat/forget`) so the deleted exchange is also cleared from active model context and RAM-RAG on the next turn.
- **RAM-RAG (`context_recall`) Stability Fixes & Cleanup**:
  - Eliminates recursive archiving of `context_recall` tool calls/outputs and already-stubbed `[archived to RAM-RAG …]` tool messages so exact `chunk_id` lookups always return verbatim original turns instead of nested recall wrappers.
  - Fixes the 800-chunk search cliff by querying FTS5 across the entire session archive and merging with the vector scan pool (`VECTOR_SCAN_LIMIT = 2,000`), keeping early original turns searchable in long sessions.
  - Preserves recent substantive user requests with their archive chunk IDs across rollovers so short follow-ups like `"Continue"` keep clear task context, and simplifies `ram-rag-context.mjs` (1,027 → 669 lines).
- **Upstream HIP Speedups & Stability Backports (`Project Maya v1.2.45`, `PolyStrata`, `Strata v0.2.44`)**:
  - Upgrades `maya-l/maya-nemochonk` to **Project Maya `1.2.45-gamma`** (`gfx1100`): measured **8.72× faster prefill** (`66.1 → 576.2 tok/s`), **1.96× faster decode** (`11.65 → 22.81 tok/s`), and **+386 more VRAM experts** on `NemoChonk-Nano-95B-A7B` (`32K` context, `MTP+lookup`) on RX 7900 XTX.
  - Backports compact-LDS `K128` INT8 WMMA prefill, `gfx11` Wave32 WMMA `Q6_K` head (gated to `n_in <= 4096`), RDNA3 DPP reductions + default-on `q4_gr_fast`, `STRATA_GDN_PAIR`, `#963` softmax padding zeroing, stream/graph safety fixes (`#507`, `#573`, `#816`, `#1066`, `#1391`), inherited child process reaping (`lifeline.py`), `strict=False` NemoChonk JSON tool parsing, and proportional VRAM headroom guards for `DFlash2` / 2-bit shortlist draft heads: measured **up to 2.08× faster prefill** (`805.1 → 1,678.4 tok/s`) and **+51.6% faster decode** (`55.40 → 83.98 tok/s`) on `ThinkingCap Qwen4-35B-A3B` (`32K` context, `MTP`), plus **84.80 tok/s** decode at 4K (**-760 MiB** DFlash2 VRAM) and **71.85 tok/s** at 32K SubQuad S2 on `Muse-Glimmer 1.5 30B`.
- **GPU-Resident SubQuad S2, WMMA Sparse Page Gather & Auto-Saved CLSA Layer Sharing**:
  - Moves SubQuad S2 routing, 2-level semantic tree, and `C1v` Barnes-Hut tail onto GPU (`subquad_gpu.cu`) with `WMMA` sparse page gather (`subquad_wmma.cuh`), SubQuad-aware `MTP` / `DFlash2` drafting, and Conservative Cross-Layer Shortlist Sharing (`subquad_clsa.cuh`).
  - Adds an auto-saved **Layer sharing (CLSA)** option (**2-layer pairs (Recommended)** vs. **4-layer groups (Experimental)**) in **Models** whenever **Subquadratic** attention is selected (`1.31×–1.36×` faster 128K routing with 2-layer pairs; `1.69×–1.84×` with 4-layer groups on RX 7900 XTX).
- **Rust SubQuad S2 Subquadratic Attention (`strata-subquad`) & Attention Mechanism Selector**:
  - Adds a standalone, zero-dependency Rust crate (`crates/strata-subquad`, linked into `strata-poly`) implementing **SubQuad S2** causal hierarchical attention (`CausalStreamingSubQIndex`, 16-token WHT / optional distilled `VisitLearnedPageIndexer` page prototypes & bounding boxes, 2-level online causal semantic tree, adaptive `g = 64 -> 16` prefill query splitting, Barnes-Hut `C1v` 2nd-order cumulant tail compensation, and demand-allocated pageable host KV slab sized dynamically from runtime OS memory telemetry with zero hardcoded GiB/MiB or hardware limits).
  - Exposes **Attention mechanism** (**Automatic**, **Standard (Full)**, **Subquadratic**) in **Models → Expert settings** with immediate auto-save and `2M` / `4M` context choices for 4M-capable GGUF models.
- **Generalized Metadata-Driven Model Family Detection & Loading + Simplified `native-control.mjs`**:
  - Detects and installs all supported model families (`muse-glimmer`, `inkling2` / `inkling2_loop`, `gemma4`, `qwen4exp`, `qwen35moe`, `clover_moe`, `glm_moe_dsa`, `deepseek_v2`, `lfm2moe`, `flint`, `kolibri1`, `laguna`, and `nemochonk`) directly from binary GGUF header metadata and structural tensor geometry (`poly_gguf.py`, `model-capabilities.mjs`, `hugging-face.mjs`, `local-models.mjs`, `studio-models.mjs`, `native-control.mjs`).
  - De-overengineers and formats `app/host/server/native-control.mjs` with a concise module header, clean 2-space formatting, and shared atomic preference persistence.
- **VM-Compatible Host Memory Pinning Fallback (`Qwen3.8 Flash Next`, `BasinKV` & `DFlash2`)**:
  - Automatically retries without `--kv-resident` when host RAM page-locking (`hipHostMalloc` / `cudaMallocHost`) is refused alongside active VMs or `memlock` limits, falls back to pageable host memory in `BasinKV` and `MuseGlimmer` `DFlash2`, and checks dimensionless `/proc/meminfo` commit/swap pressure before enabling `--kv-resident`.
- **Muse Glimmer 1.5 & Custom 4D-Padded GGUF Loading Fix (`strata-poly` & GGUF Readers)**:
  - Normalizes `ggml`-style trailing-`1`-padded 4D tensor dimensions (`[d0, d1, 1, 1]` → `[d0, d1]`, `[d0, 1, 1, 1]` → `[d0]`) in `strata-poly`'s GGUF parser (`gguf_reader.hpp`), Python `GGUFFile`, `nemochonk.py`, and `gguf.mjs` so third-party/abliterated quantizations that serialize `n_dims = 4` for all tensors (such as `Abiray/Muse-Glimmer-1.5-30B-Uncensored-abliterated-IT-GGUF`) load cleanly instead of failing with `bad block_count or embedding_length`.
  - Refines built-in MTP block detection in `gguf.mjs` so >40-layer non-NemoChonk models (such as 52-layer Muse Glimmer) do not match `blk.40.*` as an MTP block.
- **Generalized Drafting (`Previsão`) & Full Maya-L `1.2.35-gamma` GGUF Tensor Support**:
  - Generalizes family-level drafting resolution (`Auto / MTP / Off` across `nemochonk`, `nemochonk-uncensored`, and `nemochonk-maya`; `Auto / DFlash2 / Off` across `muse-glimmer`) and auto-saves `Drafting` choices immediately when changed.
  - Inspects GGUF tensor directories directly (across single and split shards, reading zero weights) for every tensor layout supported by `maya-l/maya-nemochonk` (`1.2.35-gamma` — `MXFP4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, and `IQ2_XXS`–`IQ4_XS` routed experts with `F32`/`BF16`/`Q8_0`/`Q6_K`/`Q4_K` `token_embd`, plus built-in MTP block detection) so custom-named conversions such as `NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality.gguf`, `UD-*`, `IQ*`, Unsloth Studio caches, and local `.gguf` imports run on `maya-l` with AVX-512 CPU+GPU hybrid MoE, `--kv q8` above 32K context, physical CPU core headroom, Vision, and MTP drafting.
  - Preserves `Auto` drafting by default on background Hugging Face and Catalog downloads, seamlessly migrates pre-upgrade custom NemoChonk run configs in place on load, and normalizes `--kv` format names (`int8`/`q4_0`/`fp16` → `q8`/`f16`) for `maya-l`.
- **Automatic Persistence for Low-RAM Mode (`Modo de pouca RAM`) & Context Memory**:
  - Auto-saves **Low-RAM mode** (`Automatic` / `Keep experts in RAM` / `Read experts from disk`) and **Context memory** immediately to `strata-<model>.json` when changed on an installed model, fixes hydration clobbering back to `Automatic`, and wires zero-copy `MAYA_NC_CPU_MMAP=1` (`mmap`) vs resident RAM (`MAYA_NC_CPU_COPY=1`) on NemoChonk alongside `--resident-experts` / `--mmap-experts` on Flash-Next.
- **Sequential Hugging Face Download Queue & Sticky Transfer Status**:
  - Clicking **Download** on another Hugging Face model while a download is already running now queues it sequentially instead of locking out all download buttons (deduplicating repeat clicks and keeping bearer tokens out of disk journals).
  - Keeps the active transfer & queue card sticky while scrolling, adds a **Remove** button for queued downloads (`/api/native/hub/dequeue`), shows **Downloading…** / **Queued** on active/queued rows, and displays tooltips explaining why any blocked row is disabled.
- **Bundled Up-to-Date Media Downloader & JavaScript Runtime (`yt-dlp` + `deno`)**:
  - Bundles SHA-256-verified standalone **`yt-dlp` `2026.12.12`** (with embedded `yt_dlp_ejs 0.9.0` + `curl_cffi`) and **`deno` `2.9.10`** under `/usr/lib/polystrata/tools/bin/` so agent video/audio lookups and downloads no longer fail on outdated distro `yt-dlp` packages or missing JS runtimes.
  - Updates `polystrata` launcher `PATH` ordering to prefer user `~/.local/bin` first and Polystrata's bundled `/usr/lib/polystrata/tools/bin` ahead of `/usr/bin` across both desktop GUI and CLI sessions.
- **Muse Glimmer 1.5 30B Upstream Fixes (`llama.cpp`, Unsloth Studio & Strata)**:
  - **Vision (`strata-vision-muse`)**: adds `muse-glimmer-1.5` projector recognition (`llama.cpp` `#35153`), temporal `pt=2` Conv3d patch-weight summation (`v.patch_embd.weight` + `v.patch_embd.weight.1`), row-major 2D `position_embeddings` resize (`#32433`), `GGML_PREC_BF16` GEMM accumulation (`#35195`), and `2,048`-token default image budget (`Unsloth` `#25037`).
  - **Thinking, Sampling & DFlash2**: exposes Muse Glimmer's 4 native effort levels (**Low / Medium / High / X-High**, default **Medium**), maps `enable_thinking: false` to `low` instead of `xhigh`, sets model-card sampling (`temperature=1.0, top_p=0.95, top_k=64`) with Leviathan DFlash2 draft verification (`Unsloth` `#25218`), defaults `drafting` to `auto`, and strips unsupported `--prompt-cache-spread` on `strata-poly` (`#10921`).
  - **Schema-Aware ATEM Tool Calling & Structured Output**: preserves raw/nullable/union string arguments (`#10918`, `llama.cpp` `#35590`), 64-bit integer precision in `number` (`#11144`), literal `</atem:parameter>` / `</atem:invoke>` / `<|eom|>` inside code strings, Unicode `Cf` & fumbled `<|message|>` tool names (`#10919`), unfenced `to=user` ATEM calls (`#10978`), flat-tool template example rewriting, `tool_choice` forced ATEM prefixes, and `response_format` (`json_schema`, `llama.cpp` `#35795`).
- **NemoChonk 95B Concise Thinking & Parent Strata/Polystrata Merges**:
  - Maps default **Medium** effort on NemoChonk to concise `low` (keeping explicit **High** and **Max** available), strips historical assistant reasoning prior to the latest user message when `preserve_thinking` is `false`, enables `reasoning_loop_recovery = "wrap"` with bilingual CJK/Latin hesitation + token-period loop detection (`#1140`), and repairs unclosed array brackets in `[TOOL_CALLS]...[ARGS]` (`#11230`).
- **Snap Chromium & Automation Browser Sign-In Compatibility**:
  - Automatically relocates Snap Chromium persistent automation profiles out of hidden `$HOME` dot-directories into `~/snap/chromium/common/polystrata-automation-profile` so Ubuntu Snap confinement can open the shared profile without crashing, and surfaces a clear Google/SSO guidance banner when using Chromium.
- **Includes all Revision 93–94 upgrades**:
  - **Desktop Window Recovery (`polystrata-desktop`)**: Wayland/display disconnects automatically reopen the desktop window on relaunch.
  - **Robot-Friendly, Zero-CAPTCHA Web Search**: DuckDuckGo → Bing with automatic Wikipedia MediaWiki + OpenLibrary JSON API fallback, plus **Tavily**, **Brave Search**, and **Local SearXNG** in **Settings → Tools → Web search**.
  - **Configurable Active Text-Only RAM-RAG Context Cap (`context_recall`)**: `< 25 ms` in-RAM SQLite FTS5 + Int8 vector rollover (`Settings → Context and memory → Chat context`) with stable Turn-1 `context_recall` registration.
  - **Persistent Automation Browser, Native Chrome Sign-In & Model/Settings Persistence**: one-click sidebar Automation Browser, native unmodified **Sign in** window, Chromium exit-code-21 recovery, last-used model persistence, and NemoChonk physical CPU core headroom (`57–75 tok/s`).
- **Includes all Revision 83–85 upgrades**:
  - Interactive, 40 FPS zero-rerender Live Sidebar Visual Browser with multi-window / popup (`window.open` / `target="_blank"`) tab strip and Back/Refresh controls.
  - **NemoChonk Nano 95B (`maya-nemochonk` 1.2.35-gamma)**: parallel `MADV_HUGEPAGE` RAM loading, two-shot cold-session hot-expert VRAM rebalancing + periodic `.nc_eprof` saving (`59.1–73.3 tok/s` decode and `465–518 tok/s` prefill on RX 7900 XTX + Ryzen 7 8700G, `UD-Q4_K_XL` at 204.8K context), and automatic `--kv q8` above 32K context.
  - **Muse Glimmer 1.5 30B (`strata-poly` DFlash2 + RDNA3 `Q4_K` verify)**: `hidden_size=6656` DFlash2 fixes, BF16 selector codebooks, auto `Q4_0` draft head, dense-GPU verify slope tuning, and RDNA3 LDS-staged `Q4_K`/`Q5_K` verification (`46.6–50.4 tok/s` with `68–73%` draft acceptance on RX 7900 XTX).
  - **Agent context & stability**: bundled `strata-vision-muse`, Muse Glimmer thinking/vision support, improved context-window budgeting, automatic conversation parking, and IPv4/SSL retry for model resource downloads.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

## Install or upgrade

Download the matching `.deb` into a folder. Open a terminal there and run

```bash
sudo apt install ./polystrata-gamma_*.deb
```

Quit and reopen **Polystrata-γ**. Model files, the AMD runtime and optional drafting resources are downloaded separately as needed.

## Compatibility

Browser tools require an installed Chrome, Edge or Chromium. You can set `STRATA_BROWSER_PATH` to a specific executable. Development tools use programs installed on your system. The bundled PolyStrata engine targets gfx1100, gfx1101, gfx1102 and gfx1151. Gamma’s extra Qwen4 DFlash2 and Loop builds target gfx1100.
"""


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True)


def verify_release():
    url = gh("release", "view", tag, "--json", "apiUrl", "--jq", ".apiUrl").strip()
    data = json.loads(gh("api", url))
    if data["target_commitish"] != commit:
        raise ValueError("Existing release targets a different source revision")
    remote = {asset["name"]: asset["digest"] for asset in data["assets"]}
    return data["draft"], remote


exists = subprocess.run(["gh", "release", "view", tag], stdout=subprocess.DEVNULL)
with tempfile.NamedTemporaryFile("w") as file:
    file.write(notes)
    file.flush()
    if exists.returncode:
        gh("release", "create", tag, "--draft", "--target", commit, "--title", title, "--notes-file", file.name)
    draft, remote = verify_release()
    if remote != expected:
        if not draft or remote.keys() - expected.keys():
            raise ValueError("Unexpected release assets. Refusing to overwrite.")
        gh("release", "upload", tag, *assets, "--clobber")
        draft, remote = verify_release()
        if remote != expected:
            raise ValueError("Uploaded files do not match the tested packages")
    if draft:
        gh("release", "edit", tag, "--draft=false", "--prerelease=false", "--latest",
           "--notes-file", file.name, "--title", title)
print(gh("release", "view", tag, "--json", "url", "--jq", ".url"))
