"""build_cards.py - the quantization recipe that turns the merged BF16 body into the published cards, using the
engine's own ``llama-quantize`` (``--pure`` = no imatrix, ``--allow-requantize`` is harmless on a BF16 source).

Cards (stem ``DFlash2-Qwen4-35B-A3B-Agent-Merge-``):

* ``-bf16.gguf``        - the merged body as it comes out of ``ties`` (reference, 801 MB);
* ``-iq4nl-bf16sel.gguf`` - IQ4_NL blocks and fc, BF16 selectors and conv projections, F32 norms (recommended, 417 MB);
* ``-q2kx.gguf``        - FFN and conv projections Q2_K, fc Q4_K, selectors Q3_K, selector_hidden Q5_K (smallest, 165 MB).

The recipe is pure ``llama-quantize`` CLI; this module runs it, inventories every output tensor with
``ggufio`` and writes ``card/build.json`` (sizes, SHA-256, tensor groups per card).

    python -m q4c_merge.build_cards --composite composite-bf16.gguf --out-dir <cards dir> \\
        --llama-quantize <llama.cpp bin>/llama-quantize --manifest card/build.json [--only iq4nl-bf16sel,q2kx]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from . import ggufio

STEM = "DFlash2-Qwen4-35B-A3B-Agent-Merge-"
RECIPES = {                                              # suffix -> (base type, --tensor-type overrides)
    "bf16": (None, []),
    "iq4nl-bf16sel": ("IQ4_NL", [r"selector_.*\.weight=BF16", r"blk\..*\.conv_proj\.weight=BF16"]),
    "q2kx": ("Q4_K", [r"blk\..*\.ffn_(gate|up|down)\.weight=Q2_K", r"blk\..*\.conv_proj\.weight=Q2_K",
                      r"selector_hidden\.weight=Q5_K", r"selector_(predecessor|successor)\.weight=Q3_K", r"fc\.weight=Q4_K"]),
}


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def inventory(path: str) -> dict:
    """Tensor groups of a GGUF file: {group: {"type", "n", "bytes"}}."""
    g = ggufio.GGUF.open(path)
    groups = {}
    for name, t in g.tensors.items():
        key = name.split(".")[0] if name.startswith("blk.") else name
        grp = groups.setdefault(key, {"type": ggufio.TYPE_NAMES.get(t.gtype, str(t.gtype)), "n": 0, "bytes": 0})
        grp["n"] += 1
        grp["bytes"] += t.nbytes
    return {"n_tensors": len(g.tensors), "groups": groups}


def quantize(src: str, out: str, qtype: str, overrides: list[str], exe: str) -> float:
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}; delete it first")
    cmd = [exe, "--pure", "--allow-requantize"]
    for o in overrides:
        cmd += ["--tensor-type", o]
    cmd += [src, out, qtype]
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not os.path.exists(out):
        raise SystemExit(f"llama-quantize rc={r.returncode}\n{r.stdout.decode('utf-8', 'replace')[-600:]}")
    return round(time.time() - t0, 1)


def build(composite: str, out_dir: str, exe: str, only: list[str] | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    res = {"composite": {"file": os.path.basename(composite), "size": os.path.getsize(composite), "sha256": sha256_file(composite)},
           "recipes": {k: {"base_type": v[0], "overrides": v[1]} for k, v in RECIPES.items()}, "cards": {}}
    for suffix, (qtype, overrides) in RECIPES.items():
        if only and suffix not in only:
            continue
        out = os.path.join(out_dir, STEM + suffix + ".gguf")
        if qtype is None:
            if not os.path.exists(out):
                shutil.copyfile(composite, out)
            sec = 0.0
        else:
            sec = quantize(composite, out, qtype, overrides, exe)
        res["cards"][suffix] = {"file": os.path.basename(out), "size": os.path.getsize(out), "sha256": sha256_file(out),
                                "seconds": sec, **inventory(out)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--composite", required=True, help="merged BF16 GGUF from q4c_merge.ties")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--llama-quantize", required=True, help="path to llama-quantize of the engine the cards will run on")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--only", help="comma separated suffixes (default: all three)")
    a = ap.parse_args(argv)
    res = build(a.composite, a.out_dir, a.llama_quantize, a.only.split(",") if a.only else None)
    os.makedirs(os.path.dirname(os.path.abspath(a.manifest)), exist_ok=True)
    json.dump(res, open(a.manifest, "w", encoding="utf-8"), indent=1)
    for k, v in res["cards"].items():
        print(f"CARD_OK {v['file']} {v['size']} bytes sha256 {v['sha256'][:16]} ({v['seconds']} s)")
    print("BUILD_CARDS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
