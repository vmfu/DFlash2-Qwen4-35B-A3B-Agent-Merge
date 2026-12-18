# Build code and measurements for a DFlash2 draft for Qwen4-35B-A3B made by merging three agent drafts

[![Model on Hugging Face](https://img.shields.io/badge/Hugging_Face-Model-ffc61c?logo=huggingface)](https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Qwen4-35B-A3B-Agent-Merge&query=%24.downloads&label=downloads&color=yellow))](https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-unittest-green)](tests/)

<div align="center"><sub>No sponsor, no funding: this project runs on stars alone. If this helped, leave a <b>★</b> — and a ♥ on the <a href="https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge">model card</a>.</sub></div>

**A DFlash2 draft for Qwen4-35B-A3B made without training: the RadixArk draft merged with the dari-ai and quant-mind agent fine-tunes of it by TIES-Merging, quantized three ways for llama.cpp.**

The model card with the measurements is [hf/README.md](hf/README.md) - the same text is published at [ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge](https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge).

On tool-call agent trajectories (greedy, `n_max 4`, two task sets): tau 3.40 / 3.33 against 2.66 / 2.71 for the base draft (+28 % / +23 %), +1-3 % over the best parent, parity on general text.

## Contents

- `hf/README.md` - the model card: what is in the repository, quick start, tau per verification round, stock-engine results, memory, what was tried.
- `q4c_merge/` - the build code: `convert` (Hugging Face safetensors to GGUF with the DFlash2-Qwen4 layout of a template file), `ties` (the TIES merge, numpy), `build_cards` (the `llama-quantize` recipe of the three cards), `ggufio` (the tensor directory of a GGUF file).
- `card/` - `merge.json`, `convert.json`, `build.json`: every input and output with size and SHA-256.
- `docs/measurements.md` - every number of the card with its run.
- `diagrams/` - the two figures of the card (Mermaid sources and SVG).
- `tests/` - unit tests of the parts that must be bit-faithful (TIES core, BF16 rounding, GGUF directory, conversion).

## Reproduce the cards from the parents

All three parents publish safetensors only. `q4c_merge.convert` turns each into a GGUF with the DFlash2-Qwen4 layout of a
template file; any BF16 GGUF of that layout works as the template - this repository's `bf16` card is one.

```bash
# 1) parents: safetensors -> GGUF (same tensor layout)
python -m q4c_merge.convert RadixArk/model.safetensors      DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf radixark-bf16.gguf --manifest card/convert-radixark.json
python -m q4c_merge.convert dari-ai/model.safetensors       DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf dari-bf16.gguf      --manifest card/convert-dari.json
python -m q4c_merge.convert quant-mind/model.safetensors    DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf quantmind-bf16.gguf --manifest card/convert-quantmind.json
# 2) TIES merge on top of the RadixArk body
python -m q4c_merge.ties --base radixark-bf16.gguf \
    --parent dari=dari-bf16.gguf:0.55 --parent quantmind=quantmind-bf16.gguf:0.25 \
    --out merge-bf16.gguf --manifest card/merge.json
# 3) quantization recipe of the three cards
python -m q4c_merge.build_cards --composite merge-bf16.gguf --out-dir cards \
    --llama-quantize <llama.cpp bin>/llama-quantize --manifest card/build.json
python -m unittest discover -s tests
```

The three files step 3 produces are the published cards byte for byte (SHA-256 in `card/build.json`; see `docs/measurements.md`).

## License

Apache 2.0. The cards derive from three Apache-2.0 drafts by RadixArk, dari-ai and quant-mind; see [NOTICE.txt](NOTICE.txt).
