"""ggufio.py - the smallest GGUF reader the merge needs: where every tensor starts in the file.

Only the tensor directory of a GGUF v3 file is parsed (metadata values are skipped, not
decoded).  A card is produced by copying the template file and overwriting the tensor
bytes in place, so no metadata is ever re-written and the header stays byte-identical
to the template.  Supported tensor types: F32, F16 and BF16 (the draft bodies here are
BF16/F32 files; quants are made afterwards by ``llama-quantize``).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

MAGIC = b"GGUF"
TY_F32, TY_F16, TY_BF16 = 0, 1, 30
TYPE_NAMES = {0: "F32", 1: "F16", 24: "I32", 25: "I16", 26: "I8", 27: "I64", 28: "F64", 30: "BF16"}
ITEM_BYTES = {0: 4, 1: 2, 24: 4, 25: 2, 26: 1, 27: 8, 28: 8, 30: 2}      # F32, F16, I32, I16, I8, I64, F64, BF16
# block quants: type -> (elements per block, bytes per block); enough for the sizes the cards use
QUANT_BLOCKS = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 22), 8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (64, 110),
                12: (32, 144), 13: (32, 176), 14: (32, 210), 15: (32, 212), 16: (256, 66), 17: (256, 74), 18: (256, 66),
                19: (256, 98), 20: (32, 18), 21: (256, 56), 22: (256, 59), 23: (256, 66), 29: (256, 82)}
TYPE_NAMES.update({k: v for k, v in {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
                                      13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ2_S", 19: "IQ3_XXS", 20: "IQ4_NL",
                                      21: "IQ3_S", 22: "IQ2_M", 23: "IQ4_XS", 29: "IQ4_XS"}.items()})

# GGUF metadata value types (for skipping)
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple          # GGUF order: ne[0] is the fastest axis
    gtype: int
    offset: int          # from the start of the tensor data block

    @property
    def nbytes(self) -> int:
        n = int(np.prod(self.dims, dtype=np.int64))
        if self.gtype in ITEM_BYTES:
            return ITEM_BYTES[self.gtype] * n
        block, size = QUANT_BLOCKS[self.gtype]
        return n // block * size

    @property
    def shape(self) -> tuple:
        """numpy shape (slowest axis first) = reversed GGUF dims."""
        return tuple(int(x) for x in self.dims)[::-1]


class GGUF:
    """Tensor directory of a GGUF file. Usage: ``g = GGUF.open(path); f.seek(g.data_start + t.offset)``."""

    def __init__(self, path: str):
        self.path = path
        self.tensors: dict[str, TensorInfo] = {}
        self.alignment = 32
        self.version = 0
        self._parse()
        self.data_start = self._data_start

    @staticmethod
    def open(path: str) -> "GGUF":
        return GGUF(path)

    def _parse(self):
        with open(self.path, "rb") as f:
            self._parse_stream(f)

    def _parse_stream(self, f):
        def rd(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr():
            n = rd("<Q")
            return f.read(n).decode("utf-8", "replace")

        def skip(vt):
            if vt in _SCALAR:
                f.read(struct.calcsize(_SCALAR[vt]))
            elif vt == 8:
                rstr()
            elif vt == 9:
                et, n = rd("<I"), rd("<Q")
                for _ in range(n):
                    skip(et)
            else:
                raise ValueError(f"unknown GGUF metadata type {vt}")

        if f.read(4) != MAGIC:
            raise ValueError("not a GGUF file")
        self.version = rd("<I")
        if self.version < 3:
            raise ValueError("only GGUF v3 is supported")
        n_tensors, n_kv = rd("<Q"), rd("<Q")
        for _ in range(n_kv):
            key = rstr()
            vt = rd("<I")
            if key == "general.alignment" and vt in _SCALAR:
                self.alignment = rd(_SCALAR[vt])
            else:
                skip(vt)
        infos = []
        for _ in range(n_tensors):
            name = rstr()
            n_dims = rd("<I")
            dims = tuple(rd("<Q") for _ in range(n_dims))
            gtype, offset = rd("<I"), rd("<Q")
            infos.append(TensorInfo(name, dims, gtype, offset))
        self._data_start = (f.tell() + self.alignment - 1) // self.alignment * self.alignment
        self.tensors = {t.name: t for t in infos}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def read_tensor(f, g, t: TensorInfo) -> np.ndarray:
    """Tensor as float32 with numpy shape (slowest axis first); ``g`` only supplies ``data_start``."""
    f.seek(g.data_start + t.offset)
    return from_bytes(f.read(t.nbytes), t.gtype, t.dims)


def from_bytes(raw: bytes, gtype: int, dims) -> np.ndarray:
    shape = tuple(int(x) for x in dims)[::-1]
    if gtype == TY_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    if gtype == TY_F16:
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if gtype == TY_BF16:
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape).astype(np.float32)
    raise ValueError(f"unsupported tensor type {gtype}")


def to_bytes(t: np.ndarray, gtype: int) -> bytes:
    """float32 array -> file bytes of the given type (BF16 rounds to nearest even, like torch)."""
    t = np.ascontiguousarray(t, dtype=np.float32)
    if gtype == TY_F32:
        return t.astype("<f4").tobytes()
    if gtype == TY_F16:
        return t.astype("<f2").tobytes()
    if gtype == TY_BF16:
        u = t.view(np.uint32)
        rounded = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
        return rounded.tobytes()
    raise ValueError(f"unsupported tensor type {gtype}")
