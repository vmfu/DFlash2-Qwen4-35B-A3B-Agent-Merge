"""ties.py - TIES-Merging of DFlash2 draft bodies that share one GGUF layout.

TIES-Merging (Yadav et al., 2023) on top of a base body, per tensor:

1. trim   - every task vector  D_i = w_i - w_base  keeps the ``density`` share of its
            largest-magnitude elements, the rest is set to zero;
2. elect  - the sign at every position is the sign with the largest weighted sum |D_i| * c_i;
3. merge  - the weighted mean of only those w_i whose sign agrees with the elected sign;
            w = w_base + merged D  (computed as that weighted mean itself - the same thing
            algebraically, and it returns a single parent's exact values when there is one).

Pure numpy, float32.  The file level (``merge_files``) copies the base file and overwrites
the tensor bytes in place, so the metadata block stays byte-identical to the base.

    python -m q4c_merge.ties --base radixark-bf16.gguf --out composite.gguf --manifest m.json \\
        --parent dari=dari-agent-bf16.gguf:0.55 --parent quantmind=uncensored-agent-bf16.gguf:0.20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

from . import ggufio


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _keep_mask(d: np.ndarray, k: int) -> np.ndarray:
    """Top-k by |d| (ties at the threshold kept, zeros never kept) - as torch.kthvalue in the reference."""
    n = d.size
    if k >= n:
        return d != 0
    thr = np.partition(np.abs(d).ravel(), n - k)[n - k]          # k-th largest |d|
    return (np.abs(d) >= thr) & (d != 0)


def ties_merge(base: np.ndarray, parents: list[np.ndarray], coefs: list[float], density: float = 0.75) -> np.ndarray:
    """base, parents: float32 arrays of one shape; coefs: task weights. Returns the merged float32 array."""
    base = base.astype(np.float32)
    deltas = [p.astype(np.float32) - base for p in parents]
    k = int(density * deltas[0].size) if density < 1.0 else deltas[0].size
    keep = [_keep_mask(d, k) for d in deltas]
    mag = np.zeros_like(base)
    sgn = np.zeros_like(base)
    for d, c, kp in zip(deltas, coefs, keep):
        mag = mag + np.where(kp, np.abs(d), np.float32(0)).astype(np.float32) * np.float32(c)
        sgn = sgn + np.where(kp, np.sign(d), np.float32(0)).astype(np.float32) * np.float32(c)
    elected = np.sign(sgn)
    num = np.zeros_like(base)
    den = np.zeros_like(base)
    for p, d, c, kp in zip(parents, deltas, coefs, keep):
        agree = kp & (np.sign(d) == elected)
        num = num + np.where(agree, p.astype(np.float32) * np.float32(c), np.float32(0)).astype(np.float32)
        den = den + np.where(agree, np.float32(c), np.float32(0)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        merged = np.where(den > 0, num / den, base)
    return merged.astype(np.float32)


def merge_tensors(tensors: dict, weights: dict, density: float):
    """tensors: {label: float32 array}, the first label is the base; weights: {label: coef}.
    Returns (merged, stats). With one parent at density 1 the parent comes back unchanged (identity)."""
    labels = list(tensors)
    base = tensors[labels[0]]
    others = labels[1:]
    if not others:
        return base.copy(), {"mode": "identity"}
    coefs = [float(weights[o]) for o in others]
    merged = ties_merge(base, [tensors[o] for o in others], coefs, density)
    stats = {"cos_to_base": cosine(merged, base),
             "cos_to_parents": {o: cosine(merged, tensors[o]) for o in others},
             "cos_parents_to_base": {o: cosine(tensors[o], base) for o in others},
             "delta_norm_ratio": float(np.linalg.norm(merged - base) / (np.linalg.norm(base) + 1e-30))}
    return merged, stats


def merge_files(base_path: str, parents: list[tuple[str, str, float]], out_path: str, density: float) -> dict:
    """parents: [(label, path, coef)]. Copies base_path to out_path and overwrites every tensor with the merge."""
    gb = ggufio.GGUF.open(base_path)
    ds = gb.data_start
    base_tensors = dict(gb.tensors)
    gp = []
    for label, path, coef in parents:
        g = ggufio.GGUF.open(path)
        if dict(g.tensors) != base_tensors:
            raise SystemExit(f"{label}: tensor directory differs from the base template")
        gp.append((label, path, coef, g.data_start))
    manifest = {"base": os.path.basename(base_path), "base_sha256": sha256_file(base_path), "parents": [], "density": density, "tensors": {}}
    shutil.copyfile(base_path, out_path)
    with open(base_path, "rb") as fb, open(out_path, "r+b") as out:
        files = [(label, open(path, "rb"), dsz) for label, path, coef, dsz in gp]
        try:
            for name, t in base_tensors.items():
                tb = ggufio.read_tensor(fb, gb, t)
                tensors = {"base": tb}
                for (label, pf, dsz), (lbl, path, coef) in zip(files, parents):
                    tensors[label] = ggufio.read_tensor(pf, _View(dsz), t)
                merged, stats = merge_tensors(tensors, {l: c for l, _, c in parents}, density)
                if not np.isfinite(merged).all():
                    raise SystemExit(f"non-finite values in {name}")
                raw = ggufio.to_bytes(merged, t.gtype)
                if len(raw) != t.nbytes:
                    raise SystemExit(f"{name}: {len(raw)} bytes written, {t.nbytes} expected")
                out.seek(ds + t.offset)
                out.write(raw)
                manifest["tensors"][name] = {"type": ggufio.TYPE_NAMES.get(t.gtype, t.gtype), "dims": list(t.dims), **stats}
        finally:
            for _, pf, _ in files:
                pf.close()
    for label, path, coef, _ in gp:
        manifest["parents"].append({"label": label, "path": os.path.basename(path), "coef": coef, "sha256": sha256_file(path)})
    manifest["out"] = os.path.basename(out_path)
    manifest["out_size"] = os.path.getsize(out_path)
    manifest["out_sha256"] = sha256_file(out_path)
    manifest["min_cos_to_base"] = min(v.get("cos_to_base", 1.0) for v in manifest["tensors"].values())
    return manifest


class _View:
    """data_start carrier for read_tensor (a parent file shares the base's tensor directory)."""

    def __init__(self, data_start: int):
        self.data_start = data_start


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base body and layout template (RadixArk BF16 GGUF)")
    ap.add_argument("--parent", action="append", default=[], help="label=path.gguf:coef (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--density", type=float, default=0.75, help="share of elements kept per task vector")
    a = ap.parse_args(argv)
    t0 = time.time()
    parents = []
    for p in a.parent:
        label, rest = p.split("=", 1)
        path, coef = rest.rsplit(":", 1)
        parents.append((label, path, float(coef)))
    density = 1.0 if len(parents) == 1 else a.density            # one parent at density 1 == that parent, bit for bit
    m = merge_files(a.base, parents, a.out, density)
    m["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.manifest)), exist_ok=True)
    json.dump(m, open(a.manifest, "w", encoding="utf-8"), indent=1)
    print(f"TIES_MERGE_OK {a.out} {m['out_size']} bytes sha256 {m['out_sha256'][:16]} | min cos to base {m['min_cos_to_base']:.6f} | {m['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
