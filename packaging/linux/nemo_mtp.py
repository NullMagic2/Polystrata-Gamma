"""NemoChonk Preview MTP, from the pinned Maya-L shard in nemochonk.json."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import urllib.request

# Offsets relative to the first MTP tensor. Leave the unused qscale tensors
# as padding so the whole head needs only one contiguous HTTP range.
START = 13995133632
TENSORS = [
    ("indexer.k_norm.bias", (128,), 30, 0),
    ("indexer.k_norm.weight", (128,), 30, 256),
    ("indexer.q_norm.bias", (3072,), 30, 512),
    ("indexer.q_norm.weight", (3072,), 30, 6656),
    ("indexer.proj.weight", (3072, 4), 30, 12800),
    ("indexer.attn_k.weight", (3072, 128), 30, 37376),
    ("indexer.attn_q_b.weight", (3072, 512), 30, 1020416),
    ("attn_k.weight", (3072, 256), 30, 4264448),
    ("attn_output.weight", (4096, 3072), 30, 7410176),
    ("attn_q.weight", (3072, 4096), 30, 34148864),
    ("attn_v.weight", (3072, 256), 30, 59412992),
    ("attn_norm.weight", (3072,), 30, 60985856),
    ("ffn_up_exps.weight", (768, 4096, 512), 39, 60992000),
    ("ffn_down_exps.weight", (4096, 768, 512), 39, 916630016),
    ("ffn_norm.weight", (3072,), 30, 1772268032),
    ("ffn_gate_inp.weight", (3072, 512), 30, 1772274176),
    ("ffn_latent_down.weight", (3072, 768), 30, 1775419904),
    ("ffn_routed_norm.weight", (768,), 30, 1780138496),
    ("ffn_latent_up.weight", (768, 3072), 30, 1780140032),
    ("exp_probs_b.bias", (512,), 0, 1784858624),
    ("ffn_up_shexp.weight", (3072, 4096), 30, 1786433536),
    ("ffn_down_shexp.weight", (4096, 3072), 30, 1813172224),
    ("ffn_pre_exp_norm.weight", (3072,), 30, 1838338048),
    ("nextn.eh_proj.weight", (6144, 3072), 30, 1840703488),
    ("nextn.shared_head_norm.weight", (3072,), 30, 1878452224),
    ("nextn.enorm.weight", (3072,), 30, 1878458368),
    ("nextn.hnorm.weight", (3072,), 30, 1878464512),
]

LENGTH = 1878470656
NAME = "mtp-nemochonk-preview-07bc6cda.gguf"


def header():
    # Standard blk.40 names for Maya's external-head loader. The base
    # provides both token embeddings and the output projection.
    def string(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    def field(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + string(v)
        if isinstance(v, list):
            return struct.pack("<IIQ41i", 9, 5, 41, *v)
        if isinstance(v, float):
            return struct.pack("<If", 6, v)
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        return struct.pack("<II", 4, v)

    meta = {
        "block_count": 41, "nextn_predict_layers": 1, "vocab_size": 262144,
        "context_length": 1048576, "embedding_length": 3072,
        "attention.head_count": 16, "attention.key_length": 256, "attention.value_length": 256,
        "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6,
        "expert_count": 512, "expert_used_count": 10, "expert_shared_count": 1,
        "expert_weights_norm": True, "expert_gating_func": 2, "router_bias_space": "score",
        "moe_latent_size": 768, "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048,
        "ssm.conv_kernel": 4, "ssm.group_count": 24, "ssm.state_size": 128,
        "ssm.time_step_rank": 24, "ssm.inner_size": 1536, "hyper_connection.count": 3,
        "feed_forward_length": [12288]*2 + [0]*36 + [12288]*2 + [0],
        "attention.head_count_kv": [int(i in (3,7,13,18,23,28,33,37,40)) for i in range(41)],
        "expert_feed_forward_length": [0 if i in (0,1,2,6,11,16,21,26,31,36,38,39) else 4096 for i in range(41)],
    }
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(TENSORS), len(meta)+1))
    data += string("general.architecture") + field("nemochonk")
    for key, value in meta.items():
        data += string("nemochonk." + key) + field(value)
    for name, dims, kind, offset in TENSORS:
        data += string("blk.40." + name)
        data += struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
    return data + bytes(-len(data) % 32)


def ensure(root):
    spec = json.loads(Path(__file__).with_name("nemochonk.json").read_text())["nemochonk-maya"]
    shard, total, _ = spec["builds"]["MXFP4"][1]
    if spec["revision"] != "07bc6cda6a4b8149bf088eb9fd6693f765dfaf98" or START + LENGTH != total:
        raise ValueError("NemoChonk MTP index does not match the source revision")
    url = f'https://huggingface.co/{spec["repo"]}/resolve/{spec["revision"]}/{shard}'
    prefix = header()
    target = root / NAME
    if target.is_file() and target.stat().st_size == len(prefix) + LENGTH:
        with target.open("rb") as src:
            if src.read(len(prefix)) == prefix:
                return
    if os.environ.get("STRATA_OFFLINE") == "1":
        raise RuntimeError("NemoChonk MTP requires a one-time 1.88 GB download. Choose Off to work offline.")
    # The caller holds the resource lock. Never publish a partial file, or
    # accept a server that ignored Range and sent the entire model shard.
    req = urllib.request.Request(url, headers={"Range": f"bytes={START}-{total-1}", "Accept-Encoding": "identity"})
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        part = Path(tmp) / NAME
        done = 0
        with urllib.request.urlopen(req, timeout=90) as response, part.open("wb") as out:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {START}-{total-1}/{total}":
                raise ValueError("Unexpected NemoChonk MTP byte range")
            out.write(prefix)
            while done < LENGTH:
                chunk = response.read(min(4 << 20, LENGTH - done))
                if not chunk:
                    raise ValueError("Incomplete NemoChonk MTP download")
                if not done and hashlib.sha256(chunk[:64]).hexdigest() != "05ba40a211d010bef922d9127323dc6e432e04cb3a23f47e546e82a077c68874":
                    raise ValueError("Unexpected NemoChonk MTP start tensor")
                out.write(chunk)
                done += len(chunk)
                print(json.dumps({"file": NAME, "bytes": LENGTH, "done": done}), flush=True)
        part.replace(target)
