"""convert.py - Hugging Face safetensors of a DFlash2 draft (``DFlash2DraftModel`` layout, 81 tensors) to a GGUF
that follows a template GGUF byte for byte in its metadata (the RadixArk BF16 file of the same architecture).

The tensor names are mapped one to one (see ``MAP`` / ``BLOCK``), BF16 bytes are copied as they are and the
GGUF dims are the safetensors shape reversed (GGUF stores the fastest axis first).  The output is a copy of
the template with every tensor body replaced - no metadata is written, so the result loads exactly where the
template loads.

    python -m q4c_merge.convert model.safetensors template-bf16.gguf out-bf16.gguf [--manifest m.json]

Requires numpy only (the safetensors header is read directly).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

import numpy as np

from . import ggufio

MAP = {
    "fc.weight": "fc.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
BLOCK = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}
_DTYPE = {"BF16": ("<u2", 2), "F16": ("<f2", 2), "F32": ("<f4", 4)}


def gguf_to_hf(name: str) -> str:
    hf = MAP.get(name)
    if hf is None and name.startswith("blk."):
        _, idx, key = name.split(".", 2)
        hf = f"layers.{idx}.{BLOCK[key]}"
    if hf is None:
        raise KeyError(f"no safetensors counterpart for GGUF tensor {name}")
    return hf


def open_safetensors(path: str) -> tuple[dict, int]:
    """-> ({name: {"dtype", "shape", "start", "end"}}, offset of the data block)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
    tensors = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        start, end = t["data_offsets"]
        tensors[name] = {"dtype": t["dtype"], "shape": list(t["shape"]), "start": start, "end": end}
    return tensors, 8 + n


def read_raw(f, st: dict, meta: dict, data_start: int) -> np.ndarray:
    dt, item = _DTYPE[meta["dtype"]]
    f.seek(data_start + meta["start"])
    n = int(np.prod(meta["shape"], dtype=np.int64))
    return np.frombuffer(f.read(n * item), dtype=dt).reshape(meta["shape"])


def convert(src: str, template: str, dst: str) -> dict:
    g = ggufio.GGUF.open(template)
    st, data_start = open_safetensors(src)
    used, plan = set(), []
    for name, t in g.tensors.items():
        hf = gguf_to_hf(name)
        if hf not in st:
            raise KeyError(f"safetensors has no tensor {hf} (for {name})")
        if tuple(st[hf]["shape"]) != t.shape:
            raise ValueError(f"{name}: shape {st[hf]['shape']} != template {t.shape}")
        used.add(hf)
        plan.append((name, t, hf))
    unused = sorted(set(st) - used)
    shutil.copyfile(template, dst)
    with open(src, "rb") as f, open(dst, "r+b") as out:
        for name, t, hf in plan:
            raw = read_raw(f, st, st[hf], data_start)
            if t.gtype == ggufio.TY_BF16 and st[hf]["dtype"] == "BF16":
                data = raw.astype("<u2").tobytes()
            else:                                                # any float source -> the template's type
                arr = raw
                if st[hf]["dtype"] == "BF16":
                    arr = (raw.astype(np.uint32) << 16).view(np.float32)
                data = ggufio.to_bytes(np.ascontiguousarray(arr, dtype=np.float32), t.gtype)
            if len(data) != t.nbytes:
                raise ValueError(f"{name}: {len(data)} bytes, {t.nbytes} expected")
            out.seek(g.data_start + t.offset)
            out.write(data)
    h = hashlib.sha256()
    with open(dst, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return {"src": os.path.basename(src), "src_sha256": _sha(src), "template": os.path.basename(template),
            "out": os.path.basename(dst), "out_size": os.path.getsize(dst), "out_sha256": h.hexdigest(),
            "tensors": len(plan), "unused_in_safetensors": unused}


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("template")
    ap.add_argument("dst")
    ap.add_argument("--manifest")
    a = ap.parse_args(argv)
    m = convert(a.src, a.template, a.dst)
    print(f"CONVERT_OK {a.dst} {m['out_size']} bytes sha256 {m['out_sha256'][:16]} | tensors {m['tensors']}, unused in safetensors: {m['unused_in_safetensors']}")
    if a.manifest:
        json.dump(m, open(a.manifest, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
