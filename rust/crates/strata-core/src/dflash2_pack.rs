//! Pure-Rust DFlash2 `.safetensors` -> `DF2P` runtime packer (Q8_0, Q4_0, BF16/Q4_0 selector).
//! Exact port of `tools/dflash2_pack.py` with zero Python or NumPy dependency.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::f16;
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Deserialize)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafeTensors {
    data: Vec<u8>,
    base: usize,
    tensors: HashMap<String, TensorEntry>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path)
            .with_context(|| format!("Failed to open safetensors: {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len > (64 << 20) {
            bail!("not a safetensors file (header too large)");
        }
        let mut data = Vec::new();
        f.read_to_end(&mut data)?;
        if data.len() < header_len {
            bail!("truncated safetensors header");
        }
        let raw_map: HashMap<String, Value> = serde_json::from_slice(&data[..header_len])?;
        let mut tensors = HashMap::new();
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let entry: TensorEntry = serde_json::from_value(v)
                .with_context(|| format!("Malformed safetensors entry for {k}"))?;
            tensors.insert(k, entry);
        }
        Ok(Self {
            data,
            base: header_len,
            tensors,
        })
    }

    fn slice(&self, name: &str) -> Result<(&TensorEntry, &[u8])> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("Missing tensor in safetensors: {name}"))?;
        let start = self.base + info.data_offsets[0];
        let end = self.base + info.data_offsets[1];
        if end > self.data.len() || start > end {
            bail!("Tensor {name} offsets out of range");
        }
        Ok((info, &self.data[start..end]))
    }

    pub fn get_float32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (info, bytes) = self.slice(name)?;
        let out = match info.dtype.as_str() {
            "BF16" => {
                if bytes.len() % 2 != 0 {
                    bail!("{name}: odd BF16 byte length");
                }
                bytes
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
                        f32::from_bits(bits)
                    })
                    .collect()
            }
            "F16" => {
                if bytes.len() % 2 != 0 {
                    bail!("{name}: odd F16 byte length");
                }
                bytes
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect()
            }
            "F32" => {
                if bytes.len() % 4 != 0 {
                    bail!("{name}: unaligned F32 byte length");
                }
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            other => bail!("{name}: unsupported dtype {other}"),
        };
        Ok((info.shape.clone(), out))
    }

    pub fn get_raw_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let (info, bytes) = self.slice(name)?;
        if info.dtype != "BF16" {
            bail!("{name}: expected BF16, found {}", info.dtype);
        }
        Ok((info.shape.clone(), bytes.to_vec()))
    }
}

pub fn quant_q8_0(w: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>> {
    if cols % 32 != 0 || w.len() != rows * cols {
        bail!("quant_q8_0: invalid matrix dimensions {rows}x{cols}");
    }
    let blocks_per_row = cols / 32;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 34);
    for block in w.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &v in block {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let inv = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in block {
            let q = (v * inv).round_ties_even().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

pub fn quant_q4_0(w: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>> {
    if cols % 32 != 0 || w.len() != rows * cols {
        bail!("quant_q4_0: invalid matrix dimensions {rows}x{cols}");
    }
    let blocks_per_row = cols / 32;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 18);
    for block in w.chunks_exact(32) {
        let mut max_abs = -1.0f32;
        let mut mx = 0.0f32;
        for &v in block {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
                mx = v;
            }
        }
        let d = mx / -8.0f32;
        let inv = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        let mut qs = [0u8; 32];
        for (idx, &v) in block.iter().enumerate() {
            let q = ((v * inv + 8.5f32) as i32).clamp(0, 15) as u8;
            qs[idx] = q;
        }
        for j in 0..16 {
            out.push(qs[j] | (qs[j + 16] << 4));
        }
    }
    Ok(out)
}

struct PackedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    offset: usize,
    data: Vec<u8>,
}

pub fn pack_dflash2(
    st_path: &Path,
    cfg_path: &Path,
    out_path: &Path,
    q4: bool,
    q4_selector: bool,
    source: Option<&str>,
) -> Result<usize> {
    let cfg_bytes = std::fs::read(cfg_path)?;
    let cfg: Value = serde_json::from_slice(&cfg_bytes)?;
    let dc = cfg
        .get("dflash_config")
        .context("Missing dflash_config in config.json")?;
    let st = SafeTensors::open(st_path)?;

    let mut tensors: Vec<PackedTensor> = Vec::new();
    let add_mat = |tensors: &mut Vec<PackedTensor>, name: &str| -> Result<()> {
        let (shape, w) = st.get_float32(name)?;
        if shape.len() != 2 {
            bail!("{name}: expected 2D matrix");
        }
        let (dtype, bytes) = if q4 {
            ("q4_0", quant_q4_0(&w, shape[0], shape[1])?)
        } else {
            ("q8_0", quant_q8_0(&w, shape[0], shape[1])?)
        };
        tensors.push(PackedTensor {
            name: name.to_string(),
            dtype,
            shape,
            offset: 0,
            data: bytes,
        });
        Ok(())
    };
    let add_vec = |tensors: &mut Vec<PackedTensor>, name: &str| -> Result<()> {
        let (shape, w) = st.get_float32(name)?;
        let mut bytes = Vec::with_capacity(w.len() * 4);
        for v in w {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push(PackedTensor {
            name: name.to_string(),
            dtype: "f32",
            shape,
            offset: 0,
            data: bytes,
        });
        Ok(())
    };

    let num_layers = cfg["num_hidden_layers"]
        .as_u64()
        .context("num_hidden_layers")? as usize;
    add_mat(&mut tensors, "fc.weight")?;
    add_vec(&mut tensors, "hidden_norm.weight")?;
    add_vec(&mut tensors, "norm.weight")?;
    for l in 0..num_layers {
        let p = format!("layers.{l}.");
        for n in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "attention_conv.kernel_projection",
            "mlp_conv.kernel_projection",
        ] {
            add_mat(&mut tensors, &format!("{p}{n}.weight"))?;
        }
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ] {
            add_vec(&mut tensors, &format!("{p}{n}.weight"))?;
        }
        add_vec(&mut tensors, &format!("{p}attention_conv.base_kernel"))?;
        add_vec(&mut tensors, &format!("{p}mlp_conv.base_kernel"))?;
    }
    add_mat(&mut tensors, "candidate_selector.hidden_projection.weight")?;
    for n in ["predecessor_codebook", "successor_codebook"] {
        let full = format!("candidate_selector.{n}");
        if q4_selector {
            let (shape, w) = st.get_float32(&full)?;
            let bytes = quant_q4_0(&w, shape[0], shape[1])?;
            tensors.push(PackedTensor {
                name: full,
                dtype: "q4_0",
                shape,
                offset: 0,
                data: bytes,
            });
        } else {
            let (shape, bytes) = st.get_raw_bf16(&full)?;
            tensors.push(PackedTensor {
                name: full,
                dtype: "bf16",
                shape,
                offset: 0,
                data: bytes,
            });
        }
    }

    let taps = dc["target_layer_ids"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|v| v.to_string()))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();
    let src_str = source
        .unwrap_or("incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744")
        .replace(' ', "_");
    let val_str = |v: &Value| -> String {
        match v {
            Value::String(s) => s.replace(' ', "_"),
            Value::Number(n) => n.to_string(),
            _ => v.to_string().replace(' ', "_"),
        }
    };

    let mut lines = vec![
        format!("cfg hidden {}", val_str(&cfg["hidden_size"])),
        format!("cfg layers {num_layers}"),
        format!("cfg heads {}", val_str(&cfg["num_attention_heads"])),
        format!("cfg kv_heads {}", val_str(&cfg["num_key_value_heads"])),
        format!("cfg head_dim {}", val_str(&cfg["head_dim"])),
        format!("cfg inter {}", val_str(&cfg["intermediate_size"])),
        format!("cfg window {}", val_str(&cfg["sliding_window"])),
        format!(
            "cfg rope_theta {}",
            val_str(&cfg["rope_parameters"]["rope_theta"])
        ),
        format!("cfg eps {}", val_str(&cfg["rms_norm_eps"])),
        format!("cfg block {}", val_str(&dc["block_size"])),
        format!("cfg conv_group {}", val_str(&dc["conv_group_size"])),
        format!("cfg conv_kernel {}", val_str(&dc["conv_kernel_size"])),
        format!("cfg mask_token {}", val_str(&dc["mask_token_id"])),
        format!("cfg rank {}", val_str(&dc["selector_rank"])),
        format!("cfg top_k {}", val_str(&dc["selector_top_k"])),
        format!("cfg taps {taps}"),
        format!("cfg vocab {}", val_str(&cfg["vocab_size"])),
        format!("cfg source {src_str}"),
    ];

    let mut off = 0usize;
    for t in &mut tensors {
        off = (off + 255) & !255;
        t.offset = off;
        off += t.data.len();
        let (rows, cols) = if t.shape.len() < 2 {
            (t.shape.first().copied().unwrap_or(1), 1usize)
        } else {
            let leading: usize = t.shape[..t.shape.len() - 1].iter().product();
            (leading, *t.shape.last().unwrap())
        };
        lines.push(format!(
            "t {} {} {} {} {} {}",
            t.name,
            t.dtype,
            rows,
            cols,
            t.offset,
            t.data.len()
        ));
    }
    lines.push("end".to_string());

    let mut js = (lines.join("\n") + "\n").into_bytes();
    let pad = (4096 - ((js.len() + 12) % 4096)) % 4096;
    js.resize(js.len() + pad, b' ');

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let out_file = File::create(out_path)?;
    let mut w = BufWriter::new(out_file);
    w.write_all(b"DF2P")?;
    w.write_all(&1u32.to_le_bytes())?;
    w.write_all(&(js.len() as u32).to_le_bytes())?;
    w.write_all(&js)?;
    let base = 12 + js.len();
    for t in &tensors {
        w.seek(SeekFrom::Start((base + t.offset) as u64))?;
        w.write_all(&t.data)?;
    }
    w.flush()?;
    let total = base + off;
    eprintln!(
        "wrote {}: {} tensors, {:.1} MB",
        out_path.display(),
        tensors.len(),
        (total as f64) / 1e6
    );
    Ok(total)
}
