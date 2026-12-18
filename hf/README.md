---
license: apache-2.0
library_name: llama.cpp
pipeline_tag: text-generation
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
tags:
- gguf
- llama.cpp
- llama-cpp
- dflash
- dflash2
- block-diffusion
- speculative-decoding
- draft-model
- qwen4
- qwen4-35b-a3b
- ties-merge
- model-merge
- agent
- tool-use
- coding-agent
- iq4_nl
- q2_k
---

# DFlash2 draft for Qwen4-35B-A3B: a training-free merge of three agent drafts ("Agent-Merge")

[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Qwen4-35B-A3B-Agent-Merge&query=%24.downloads&label=downloads&color=yellow))](https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/vmfu/DFlash2-Qwen4-35B-A3B-Agent-Merge/blob/main/LICENSE)

<div align="center"><sub>No sponsor, no funding: this project runs on likes alone. If this card helped, tap <b>♥</b> on the Hub.</sub></div>

**Three GGUF cards of a DFlash2 draft for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) made by merging three published drafts with TIES-Merging - no training, no new data, one evening of compute.**

On tool-call agent trajectories (greedy, `n_max 4`, two task sets) the merged draft verifies **3.40 / 3.33 tokens per round against 2.66 / 2.71 for its base draft** (+27.8 / +22.5 % tau, +27.6 / +20.7 % decode) and stays at parity with the base on general text. Against the best of its three parents the gain is small (+1.1 / +0.8 % tau, +2.7 / +1.5 % decode: a hint, not a verdict). Build code and every measurement: [vmfu/DFlash2-Qwen4-35B-A3B-Agent-Merge](https://github.com/vmfu/DFlash2-Qwen4-35B-A3B-Agent-Merge).

<img src="diagrams/merge.svg" alt="Three published drafts are converted to one GGUF layout, merged with TIES (trim, elect, merge) and quantized into three cards" width="720">

## The problem

A DFlash2 draft is a small block-diffusion model that proposes the next few tokens for a large target. A good one for agent work must predict **tool calls, arguments and file edits**, not prose. For Qwen4-35B-A3B three teams published such drafts under Apache-2.0 - [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and two fine-tunes of it, [dari-ai/Qwen4-35B-A3B-DFlash2-Agent](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) and [quant-mind/Qwen4-35B-A3B-DFlash2-Uncensored-Agent](https://huggingface.co/quant-mind/Qwen4-35B-A3B-DFlash2-Uncensored-Agent). Each was tuned on its own trajectories, so each is better on its own tasks and none contains all of them.

Instead of training a fourth draft we merged the three task vectors on top of the RadixArk body with TIES-Merging (Yadav et al., 2023): per tensor, keep the 25 % largest-magnitude elements of every task vector (density 0.75), elect the sign with the largest weighted magnitude, and average only the tasks that agree with it. Weights: dari-ai 0.55, quant-mind 0.25. The merged body was then quantized three ways. The parents publish safetensors only; `q4c_merge.convert` turns them into GGUF with the layout of a template file and `q4c_merge.ties` reproduces the BF16 card from the three parents bit for bit.

## What is in this repository

| Card | Size | SHA-256 | What it is |
|---|---:|---|---|
| `DFlash2-Qwen4-35B-A3B-Agent-Merge-iq4nl-bf16sel.gguf` | 417 MB | `96ba1d58a15300b1afc61ae077dbf3c1cf9b922a06f9a9fd6e5e356d20b81aa9` | **Recommended.** Blocks and fc in IQ4_NL, selectors and conv projections in BF16, norms F32 - the measured card |
| `DFlash2-Qwen4-35B-A3B-Agent-Merge-q2kx.gguf` | 173 MB | `18db7074ff30abf8fb570951147e35c1d0729f440940ed18184817b2edc03871` | Smallest: FFN and conv projections Q2_K, fc Q4_K, selectors Q3_K, selector_hidden Q5_K |
| `DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf` | 801 MB | `df2d819aee92d0d92019915e726a922d5c150e88b95cd524b43fc7df08538c9e` | The merged body in BF16, the source of the two quants |

The draft has no token embedding and no output head of its own: like every DFlash2 draft for this target it borrows both from the running target model. The card file is the whole cost.

## Quick start

A llama.cpp build with `--spec-type draft-dflash2` and the Qwen4 target (the numbers below are from the Unsloth fork b12966 and mainline b13304):

```bash
huggingface-cli download ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge DFlash2-Qwen4-35B-A3B-Agent-Merge-iq4nl-bf16sel.gguf --local-dir .
llama-server -m <Qwen4-35B-A3B GGUF> -c 32768 -ngl 99 -fa on --temp 1.0 \
    --model-draft DFlash2-Qwen4-35B-A3B-Agent-Merge-iq4nl-bf16sel.gguf \
    --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0 --n-gpu-layers-draft 99
```

The target must be loaded with its per-layer embedding table (`--ple <shard 2>` for the ISTA GSQ-RCO quants, where the table is the NanoPlus-V3 shard 2; for unsloth quants the second shard holds it).

**Feature source.** The three parents were trained on the mixed attention stream of the target (`attn_mix`). Stock llama.cpp feeds a Qwen4 draft the mean of the four resident streams (`hc_stream_mean`); every card then loses 14-20 % tau (see "Running on stock llama.cpp"). A build that taps the mixed stream - the `LLAMA_Q4EXP_TAP=mixed` patch of this repository's engine notes, or an engine with `--spec-draft-feature-source attn_mix` - gives the numbers in the first table.

## Tokens per verification round

Agent trajectories: a fake Python repository, five tools (`list_dir`, `read_file`, `search`, `write_file`, `run_tests`), six tasks per set in Russian and English, up to 14 turns, greedy decoding so that trajectories are comparable. tau = tokens per verification round, from the server's `/metrics`. Trunk: ISTA GSQ-RCO IQ2_S + PLE table, ctx 32k, `-ub 512`, RTX 4070 Ti SUPER 16 GB, attn_mix build.

| Draft | tau, set 1 | tau, set 2 | decode, set 1 | decode, set 2 | tau vs base | decode vs base | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| RadixArk Q8 (base) | 2.659 | 2.714 | 173.5 t/s | 179.6 t/s | - | - | - |
| dari-ai Agent Q8 | 3.362 | 3.299 | 215.6 t/s | 213.6 t/s | +26.5 / +21.6 % | +24.3 / +18.9 % | SIGNIFICANT+ |
| **Agent-Merge IQ4_NL (this card)** | **3.398** | **3.325** | **221.4 t/s** | **216.7 t/s** | **+27.8 / +22.5 %** | **+27.6 / +20.7 %** | **SIGNIFICANT+** |

Against the best parent (dari-ai): tau +1.1 / +0.8 %, decode +2.7 / +1.5 % - both sets positive, below the 8 % threshold: a hint that the merge keeps what the fine-tunes learned on their own tasks, not a claim of a new capability.

<img src="diagrams/agents.svg" alt="Tokens per verification round on agent trajectories: base draft 2.66, best parent 3.36, merge 3.40 on the attn_mix build; 2.19 and 2.91 on stock llama.cpp" width="720">

## Mainstream trunk: unsloth UD-IQ2_XS

The same cards on a quant a 16 GB user would run - unsloth's UD-IQ2_XS of Qwen4-35B-A3B (both shards, per-layer table on the host), attn_mix build, ctx 32k, the same agent task set:

| Draft | tau | decode | tau vs base | decode vs base |
|---|---:|---:|---|---|
| RadixArk Q8 (base) | 2.855 | 155.5 t/s | +0.0 % | +0.0 % |
| dari-ai Agent Q8 | 3.431 | 180.6 t/s | +20.2 % | +16.2 % |
| Agent-Merge IQ4_NL | 3.412 | 199.9 t/s | +19.5 % | +28.6 % |

Against the best parent (dari-ai): tau -0.6 %, decode +10.6 % (greedy trajectories of the same length in this run: 7219 / 7245 tokens) - parity on tau, a hint on decode.

With `n_max 7` (same trunk, same task set):

| Draft | tau at n7 | decode at n7 | vs the same draft at n4 | vs the base at n7 |
|---|---:|---:|---|---|
| RadixArk Q8 (base) | 3.138 | 157.0 t/s | +9.9 % tau / +1.0 % decode | - |
| Agent-Merge IQ4_NL | 4.011 | 197.6 t/s | +17.6 % tau / -1.1 % decode | +27.8 % tau / +25.8 % decode |

600-token cells on the same trunk (code think-off and prose think-on, sampled at T 1.0): two passes, tau 2.605 -> 2.502 (-3.9 %) / 2.542 -> 2.618 (+2.9 %), decode 140.1 -> 136.5 t/s (-2.6 %) / 148.8 -> 154.5 t/s (+3.8 %) - opposite signs between passes: general text stays at parity (one pass is below the 8 % band either way).

GPU control passed before the run (`gpu_state PASS`).

## General text

600-token cells, code with thinking off and prose with thinking on, two restarts x four materials: tau of the base draft 2.595, of the merge 2.616 (-0.3 / +1.9 % per restart), decode +1.9 / +3.8 % - **parity** (mixed signs, no verdict). The merge is made for tool calls; on prose it costs nothing and buys nothing.

## Running on stock llama.cpp and the Unsloth fork

Mainline b13304 with its default mean tap, same trunk and trajectories:

| Draft | tau | decode | tau vs base | decode vs base |
|---|---:|---:|---|---|
| RadixArk Q8 (base) | 2.189 | 130.6 t/s | - | - |
| dari-ai Agent Q8 | 2.902 | 167.1 t/s | +32.6 % | +28.0 % |
| Agent-Merge IQ4_NL | 2.906 | 170.7 t/s | +32.8 % | +30.7 % |

The release build of the Unsloth fork (b12966, compiled by Unsloth) has no feature-source flag either and feeds the mean tap - same picture:

| Draft | tau | decode | tau vs base | decode vs base |
|---|---:|---:|---|---|
| RadixArk Q8 (base) | 2.116 | 129.7 t/s | - | - |
| dari-ai Agent Q8 | 2.789 | 166.3 t/s | +31.8 % | +28.2 % |
| Agent-Merge IQ4_NL | 2.811 | 169.3 t/s | +32.9 % | +30.5 % |

All three cards lose 14-20 % tau on the mean tap (they were trained on the mixed stream); the merge keeps its lead of about a third over its base on every engine measured. For the best absolute numbers run an attn_mix build.

## What takes memory

Draft side at ctx 32k on the kit trunk: weights in VRAM 387 MiB (IQ4_NL card; the base draft's Q8_0 body takes 401 MiB), draft KV 11 MiB, draft compute 64 MiB; the Q2_KX card is 173 MB on disk. The target's embedding and head are shared, so a smaller card does not change the window.

## Tested with

- Targets: ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ2_S (+ NanoPlus-V3 PLE table), unsloth Qwen4-35B-A3B-GGUF UD-IQ2_XS.
- Engines: Unsloth fork b12966 with the attn_mix tap; mainline b13304 (mean tap).
- Workloads: tool-call agent trajectories (two task sets), 600-token code and prose cells, greedy lossless check (1 of 3 prompts byte-identical to the bare target, two near ties after 34-39 tokens, no early divergence - the usual class of DFlash2 pairs on this fork).
- One machine, one week of sessions, decode valid only with the GPU at its reference clocks (`gpu_state PASS` before every chain).

## Not covered

Other quants of the target (the kit IQ2_S and a mainstream IQ2_XS are measured; Q4 and Q5 of the same model should behave the same but were not run), `n_max` other than 4 on the kit trunk, multi-user serving, long contexts (the trajectories are under 10k tokens), non-greedy sampling on agent work.

## What we tried

- **Reduced draft vocabulary head (not published).** A 149k-row head from the target's `output.weight` with a `d2t` tensor, on the same merged body: +0.8 / +1.2 % decode on agent trajectories for +156 MB of VRAM. Not a lever on this target; left out.
- **Smaller bodies.** The Q2_KX card loads on the lane (VALID, same trunk), reads tau 3.5 on a warm-up probe (en-code, think-off, 400 tokens) and passes the same lossless check as the IQ4_NL card (1 of 3 prompts byte-identical, two near ties). It was not run on the trajectory sets and was not compared with the IQ4_NL card: take the IQ4_NL numbers as the card's numbers and the Q2_KX file as the size option.
- **The merge itself is the small step.** +1-3 % over the best parent is at the edge of the noise of two task sets. The large step is the parents' own work on tool calls (+20-27 % over RadixArk); the merge puts it in one card without training.

## Limits, honestly

- Numbers are from one consumer GPU on one trunk per table; the engine build and the tap matter more than the card quant.
- Greedy trajectories differ numerically between drafts, so decode rates compare runs of different lengths; tau is the per-round measure and carries the verdicts.
- Nothing here was validated for quality of the generated text beyond the lossless check: speculative decoding with greedy sampling is lossless by construction, and the near ties are the engine's, not the card's.

## License

Apache License 2.0. The cards are derivatives of three Apache-2.0 drafts by RadixArk, dari-ai and quant-mind; see [NOTICE.txt](https://github.com/vmfu/DFlash2-Qwen4-35B-A3B-Agent-Merge/blob/main/NOTICE.txt). The target model is not distributed here. TIES-Merging: Yadav, Tam, Menon, Tan, Fatemi, "Ties-Merging: Resolving Interference When Merging Models", NeurIPS 2023.
