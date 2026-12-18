# Changelog

## 1.0.0 - 2026-12-18

First release.

- Three GGUF cards of a training-free TIES merge of the RadixArk, dari-ai and quant-mind DFlash2 drafts for Qwen4-35B-A3B:
  `bf16` (801 MB, reference), `iq4nl-bf16sel` (417 MB, recommended), `q2kx` (173 MB, smallest).
- Measured on tool-call agent trajectories (greedy, `n_max` 4): +27.7 / +20.7 % decode over RadixArk (two task sets),
  +2.7 / +1.4 % over the best parent (dari-ai); parity with the best parent on general text; on stock llama.cpp (mean tap)
  all three lose 14-20 % tau and the merge keeps +31 % decode over RadixArk.
- Negative result kept in the card: a reduced draft vocabulary head (d2t) gives +0.8 / +1.2 % for +156 MB - not published.
- `q4c_merge`: numpy TIES core, safetensors to GGUF converter, quantization recipe; the three published cards are
  reproduced byte for byte from the parents by the tests' real-data run described in `docs/measurements.md`.
