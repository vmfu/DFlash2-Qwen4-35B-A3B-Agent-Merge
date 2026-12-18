"""Unit tests of the parts that must be bit-faithful: TIES core (numpy port of the torch reference), the GGUF
tensor directory (mini file written with ``struct``), the safetensors -> GGUF conversion on a synthetic pair and
the quantization recipe table.  No network, no model files; numpy only.

    python -m unittest discover -s tests
"""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from q4c_merge import convert, ggufio, ties  # noqa: E402
from q4c_merge.build_cards import RECIPES   # noqa: E402


class TiesTests(unittest.TestCase):
    def test_single_parent_reproduces_parent_exactly(self):
        rng = np.random.default_rng(0)
        base = rng.standard_normal((64, 32), dtype=np.float32)
        parent = ggufio.from_bytes(ggufio.to_bytes(base + np.float32(0.1) * rng.standard_normal((64, 32), dtype=np.float32), 30), 30, (32, 64))
        merged, stats = ties.merge_tensors({"base": base, "p": parent}, {"p": 1.0}, 1.0)
        self.assertTrue(np.array_equal(merged, parent))
        self.assertAlmostEqual(stats["cos_to_parents"]["p"], 1.0, places=6)
        only, st2 = ties.merge_tensors({"base": base}, {}, 1.0)
        self.assertTrue(np.array_equal(only, base))
        self.assertEqual(st2["mode"], "identity")

    def test_identity_stats_are_honest(self):
        rng = np.random.default_rng(1)
        base = rng.standard_normal((16, 16), dtype=np.float32)
        parent = base + np.float32(0.5) * rng.standard_normal((16, 16), dtype=np.float32)
        merged, stats = ties.merge_tensors({"base": base, "p": parent}, {"p": 1.0}, 1.0)
        self.assertTrue(np.array_equal(merged, parent))
        self.assertAlmostEqual(stats["cos_to_parents"]["p"], 1.0, places=6)
        self.assertLess(stats["cos_to_base"], 1.0)

    def test_sign_election_keeps_larger_weighted_magnitude(self):
        base = np.zeros(4, dtype=np.float32)
        d_big = np.array([2.0, 2.0, 0.0, 0.0], dtype=np.float32)
        d_small = np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32)
        merged = ties.ties_merge(base, [base + d_big, base + d_small], [1.0, 0.5], density=1.0)
        self.assertTrue(np.array_equal(merged, d_big))               # '+' elected, only the agreeing task is averaged
        merged2 = ties.ties_merge(base, [base + d_big, base + d_small], [1.0, 3.0], density=1.0)
        self.assertTrue(np.array_equal(merged2, d_small))            # the larger weight flips the election

    def test_weighted_mean_of_agreeing_tasks(self):
        base = np.zeros(3, dtype=np.float32)
        d1 = np.array([2.0, 0.0, 0.0], dtype=np.float32)
        d2 = np.array([4.0, 0.0, 0.0], dtype=np.float32)
        merged = ties.ties_merge(base, [base + d1, base + d2], [0.5, 0.5], density=1.0)
        self.assertTrue(np.allclose(merged, np.array([3.0, 0.0, 0.0], dtype=np.float32)))

    def test_trim_keeps_largest_magnitudes_only(self):
        base = np.zeros(10, dtype=np.float32)
        d = np.arange(1, 11, dtype=np.float32)
        merged = ties.ties_merge(base, [base + d], [1.0], density=0.1)
        self.assertEqual(int((merged != 0).sum()), 1)
        self.assertEqual(float(merged.max()), 10.0)

    def test_zeros_stay_zero(self):
        base = np.zeros(5, dtype=np.float32)
        merged = ties.ties_merge(base, [base], [1.0], density=1.0)
        self.assertTrue(np.array_equal(merged, base))


class Bf16Tests(unittest.TestCase):
    def test_bf16_round_to_nearest_even(self):
        # 1.0 + 2^-9 is exactly half-way between two BF16 values: ties to even keeps 1.0
        x = np.array([1.0 + 2.0 ** -9, 1.0 + 3 * 2.0 ** -9, 1.0, -2.5], dtype=np.float32)
        back = ggufio.from_bytes(ggufio.to_bytes(x, ggufio.TY_BF16), ggufio.TY_BF16, (4,))
        self.assertTrue(np.array_equal(back, np.array([1.0, 1.0 + 2.0 ** -7, 1.0, -2.5], dtype=np.float32)))

    def test_f32_f16_round_trip(self):
        x = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
        self.assertTrue(np.array_equal(ggufio.from_bytes(ggufio.to_bytes(x, 0), 0, (4, 3)), x))
        self.assertTrue(np.allclose(ggufio.from_bytes(ggufio.to_bytes(x, 1), 1, (4, 3)), x, atol=1e-3))


def write_mini_gguf(path, tensors, alignment=32):
    """tensors: [(name, gtype, dims, raw)] -> writes a GGUF v3 file (one KV: general.alignment)."""
    kv = struct.pack("<I", 4) + struct.pack("<I", alignment)
    head = struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 1)
    k = struct.pack("<Q", len("general.alignment")) + b"general.alignment" + kv
    infos, data, off = b"", b"", 0
    for name, gtype, dims, raw in tensors:
        infos += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", off)
        off += len(raw)
        data += raw
    start = (4 + len(head) + len(k) + len(infos) + alignment - 1) // alignment * alignment
    with open(path, "wb") as f:
        f.write(b"GGUF" + head + k + infos + b"\0" * (start - (4 + len(head) + len(k) + len(infos))) + data)
    return start


def write_safetensors(path, tensors):
    """tensors: {name: np.float32 array} stored as BF16."""
    header, blob, off = {}, b"", 0
    for name, arr in tensors.items():
        raw = ggufio.to_bytes(arr, ggufio.TY_BF16)
        header[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blob += raw
        off += len(raw)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + blob)


class GgufioTests(unittest.TestCase):
    def test_directory_round_trip(self):
        a = (np.arange(32, dtype=np.float32).reshape(8, 4) - 16) / 8        # exactly representable in BF16
        b = np.ones((4, 4), dtype=np.float32) * 1.5
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "mini.gguf")
            start = write_mini_gguf(p, [("fc.weight", 30, (4, 8), ggufio.to_bytes(a, 30)), ("output_norm.weight", 0, (4,), ggufio.to_bytes(b[0], 0))])
            g = ggufio.GGUF.open(p)
            self.assertEqual(g.alignment, 32)
            self.assertEqual(g.data_start, start)
            self.assertEqual(g.tensors["fc.weight"].shape, (8, 4))
            self.assertEqual(g.tensors["fc.weight"].offset, 0)
            self.assertEqual(g.tensors["output_norm.weight"].nbytes, 16)
            with open(p, "rb") as f:
                self.assertTrue(np.array_equal(ggufio.read_tensor(f, g, g.tensors["fc.weight"]), a))
                self.assertTrue(np.array_equal(ggufio.read_tensor(f, g, g.tensors["output_norm.weight"]), b[0]))

    def test_quant_block_sizes(self):
        t = ggufio.TensorInfo("x", (256, 4), 10, 0)          # Q2_K: 84 bytes per 256
        self.assertEqual(t.nbytes, 84 * 4)
        t = ggufio.TensorInfo("x", (32, 3), 20, 0)           # IQ4_NL: 18 bytes per 32
        self.assertEqual(t.nbytes, 18 * 3)

    def test_recipe_table_matches_published_layout(self):
        self.assertEqual(RECIPES["iq4nl-bf16sel"][0], "IQ4_NL")
        self.assertEqual(RECIPES["q2kx"][0], "Q4_K")
        self.assertEqual(len(RECIPES["q2kx"][1]), 5)


class ConvertTests(unittest.TestCase):
    def test_safetensors_to_gguf_by_template(self):
        fc = (np.arange(32, dtype=np.float32).reshape(8, 4) - 16) / 4        # exactly representable in BF16
        q = np.ones((4, 4), dtype=np.float32) * 2
        with tempfile.TemporaryDirectory() as d:
            tpl = os.path.join(d, "tpl.gguf")
            write_mini_gguf(tpl, [("fc.weight", 30, (4, 8), ggufio.to_bytes(np.zeros((8, 4), dtype=np.float32), 30)),
                                  ("blk.0.attn_q.weight", 30, (4, 4), ggufio.to_bytes(np.zeros((4, 4), dtype=np.float32), 30))])
            st = os.path.join(d, "model.safetensors")
            write_safetensors(st, {"fc.weight": fc, "layers.0.self_attn.q_proj.weight": q})
            out = os.path.join(d, "out.gguf")
            m = convert.convert(st, tpl, out)
            self.assertEqual(m["tensors"], 2)
            self.assertEqual(m["unused_in_safetensors"], [])
            g = ggufio.GGUF.open(out)
            with open(out, "rb") as f:
                self.assertTrue(np.array_equal(ggufio.read_tensor(f, g, g.tensors["fc.weight"]), fc))
                self.assertTrue(np.array_equal(ggufio.read_tensor(f, g, g.tensors["blk.0.attn_q.weight"]), q))
            with open(tpl, "rb") as ft, open(out, "rb") as fo:
                self.assertEqual(ft.read(g.data_start), fo.read(g.data_start))               # metadata byte-identical

    def test_merge_files_overwrites_only_tensor_bytes(self):
        rng = np.random.default_rng(3)
        base = np.round(rng.standard_normal((8, 4), dtype=np.float32) * 4) / 4            # BF16-exact
        parent = np.round((base + np.float32(0.2) * rng.standard_normal((8, 4), dtype=np.float32)) * 4) / 4
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "base.gguf")
            p = os.path.join(d, "parent.gguf")
            raw = [("fc.weight", 30, (4, 8), None)]
            write_mini_gguf(b, [("fc.weight", 30, (4, 8), ggufio.to_bytes(base, 30))])
            write_mini_gguf(p, [("fc.weight", 30, (4, 8), ggufio.to_bytes(parent, 30))])
            out = os.path.join(d, "out.gguf")
            m = ties.merge_files(b, [("parent", p, 1.0)], out, 1.0)
            self.assertEqual(m["density"], 1.0)
            g = ggufio.GGUF.open(out)
            with open(out, "rb") as f:
                self.assertTrue(np.array_equal(ggufio.read_tensor(f, g, g.tensors["fc.weight"]), parent))   # one parent, density 1 = parent
            self.assertEqual(m["out_size"], os.path.getsize(b))


if __name__ == "__main__":
    unittest.main()
