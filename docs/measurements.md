# Measurements

Every number of the model card with the run it comes from. One machine, one week of sessions; each row names the
trunk, the engine build, the tap (feature source) and the run manifest. Percentages are against the base draft
(RadixArk Q8) measured in the same run.

## Setup

| Item | Value |
|---|---|
| GPU / RAM | NVIDIA GeForce RTX 4070 Ti SUPER 16 GB, driver 616.92 / 32 GB |
| Trunk A ("kit") | ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ2_S, shard 1 (sha256 d7d93422…) + PLE table IQ4_NL (NanoPlus-V3 shard 2) on the host, ctx 32k, `-ub 512` |
| Trunk B ("mainstream") | unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XS, both shards (790e2aa9… / 419b9385…), PLE on the host, ctx 32k, `-ub 512` |
| Engine, attn_mix build | Unsloth fork b12966 (`e49c75f`, `lm-studio-serv-tap`) with the mixed-stream DFlash2 tap (`--spec-draft-feature-source attn_mix`) |
| Engine, stock | mainline b13304 (`2dbf557c4`), default tap `hc_stream_mean` |
| Drafts | B0 RadixArk Q8_0 (`1e439e77…`), B1 dari-ai Agent Q8_0 (`7372805c…`), B4 merge IQ4_NL+BF16 selectors (`96ba1d58…`), B5 merge Q2_KX (`18db7074…`), `--spec-type draft-dflash2`, `n_max 4`, `p_min 0` |
| Agent trajectories | `qr_agentloop.py` / `v3w8_agentloop.py`: fake repo, 5 tools, 6 tasks per set (RU/EN), up to 14 turns, greedy (T 0), tau from `/metrics` counters |
| Cells | `dc bench.probe`, 600 tokens, code think-off (`en-code`, `ru-code`), prose think-on (`en-prose`, `ru-prose`), lane contract T 1.0 / top_p 0.95 / top_k 20 |
| Verdicts | tau: same sign in both task sets (restarts) and >= 8 % -> SIGNIFICANT, same sign < 8 % -> HINT, opposite signs -> NOISE; decode threshold 10 % |
| GPU state | `gpu_state.py` PASS before every chain (SM 2640-2850 MHz, decode of the control lane >= 85 t/s) |

## Agent trajectories, kit trunk, attn_mix build (S-431, `runs/qc05_summary.json`)

tau = tokens per verification round; decode = tokens/s of generated text over the whole run. Two independent task sets (pset 1, pset 2).

| Draft | tau pset 1 | tau pset 2 | decode pset 1 | decode pset 2 | d-tau vs B0 (1 / 2) | d-decode vs B0 (1 / 2) | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| B0 RadixArk Q8 (base) | 2.659 | 2.714 | 173.5 | 179.6 | +0.0 % / +0.0 % | +0.0 % / +0.0 % | NOISE / NOISE |
| B1 dari-ai Agent Q8 | 3.362 | 3.299 | 215.6 | 213.6 | +26.5 % / +21.6 % | +24.3 % / +18.9 % | SIGNIFICANT+ / SIGNIFICANT+ |
| B2 merge IQ4_NL + d2t head (not published) | 3.386 | 3.310 | 223.2 | 219.2 | +27.3 % / +22.0 % | +28.6 % / +22.0 % | SIGNIFICANT+ / SIGNIFICANT+ |
| B3 merge Q2_KX + d2t head (not published) | 3.303 | 3.219 | 219.3 | 213.0 | +24.2 % / +18.6 % | +26.4 % / +18.6 % | SIGNIFICANT+ / SIGNIFICANT+ |
| B4 merge IQ4_NL, borrowed head (published) | 3.398 | 3.325 | 221.4 | 216.7 | +27.8 % / +22.5 % | +27.6 % / +20.7 % | SIGNIFICANT+ / SIGNIFICANT+ |

Merge against the best parent (dari-ai): tau +1.1 % / +0.8 %, decode +2.7 % / +1.5 % - HINT (both sets positive, below the 8 % tau threshold).

Tokens generated per run differ between drafts (greedy trajectories diverge numerically between drafts): pset 1 B0 / B1 / B4 = 3268 / 2585 / 2558 rounds; acceptance 41.5 / 59.1 / 59.9 %.

## Agent trajectories, kit trunk, stock mainline b13304 (mean tap) (P2, `runs/qr_stock_agents.json`)

| Draft | tau | decode, t/s | d-tau vs B0 | d-decode vs B0 | acceptance |
|---|---:|---:|---|---|---:|
| B0 RadixArk Q8 (base) | 2.189 | 130.6 | +0.0 % | +0.0 % | 29.7 % |
| B1 dari-ai Agent Q8 | 2.902 | 167.1 | +32.6 % | +28.0 % | 47.5 % |
| B4 merge IQ4_NL, borrowed head (published) | 2.906 | 170.7 | +32.8 % | +30.7 % | 47.7 % |

Against the attn_mix build of the same kit trunk: RadixArk -17.7 %, dari-ai -13.7 %, merge -14.5 % tau. All three cards were trained on the mixed attention stream and lose on the mean tap; the merge keeps its lead over RadixArk on both engines.

## Agent trajectories, kit trunk, Unsloth fork release build b12966 (unpatched: mean tap, no feature-source flag) (P2 addendum, `runs/qr_unsloth_agents.json`)

| Draft | tau | decode, t/s | d-tau vs B0 | d-decode vs B0 | acceptance |
|---|---:|---:|---|---|---:|
| B0 RadixArk Q8 (base) | 2.116 | 129.7 | +0.0 % | +0.0 % | 27.9 % |
| B1 dari-ai Agent Q8 | 2.789 | 166.3 | +31.8 % | +28.2 % | 44.7 % |
| B4 merge IQ4_NL, borrowed head (published) | 2.811 | 169.3 | +32.9 % | +30.5 % | 45.3 % |

Against the attn_mix build of the same trunk (pset 1): RadixArk -20.4 %, merge -17.3 % tau. The release build of the fork has no `--spec-draft-feature-source`; it feeds the mean tap like mainline.

## Agent trajectories, mainstream trunk UD-IQ2_XS, attn_mix build (P3, `runs/qr_ud_agents.json`)

### n4

| Draft | tau | decode, t/s | d-tau vs B0 | d-decode vs B0 | acceptance | rounds |
|---|---:|---:|---|---|---:|---:|
| B0 RadixArk Q8 (base) | 2.855 | 155.5 | +0.0 % | +0.0 % | 46.4 % | 2520 |
| B1 dari-ai Agent Q8 | 3.431 | 180.6 | +20.2 % | +16.2 % | 60.8 % | 2091 |
| B4 merge IQ4_NL, borrowed head (published) | 3.412 | 199.9 | +19.5 % | +28.6 % | 60.3 % | 2110 |

### n7

| Draft | tau | decode, t/s | d-tau vs B0 | d-decode vs B0 | acceptance | rounds |
|---|---:|---:|---|---|---:|---:|
| B0 RadixArk Q8 (base) | 3.138 | 157.0 | +0.0 % | +0.0 % | 30.6 % | 2283 |
| B4 merge IQ4_NL, borrowed head (published) | 4.011 | 197.6 | +27.8 % | +25.8 % | 43.1 % | 1810 |

### n4_warn

First run of this block (12:32-12:52): the GPU control read 84 t/s (STATE_WARN), so its decode rates are not valid and were re-measured above; kept for the record.

| Draft | tau | decode, t/s | d-tau vs B0 | d-decode vs B0 | acceptance | rounds |
|---|---:|---:|---|---|---:|---:|
| B0 RadixArk Q8 (base) | 2.855 | 147.9 | +0.0 % | +0.0 % | 46.4 % | 2520 |
| B4 merge IQ4_NL, borrowed head (published) | 3.412 | 179.8 | +19.5 % | +21.6 % | 60.3 % | 2110 |

### n7_warn

First run of this block (12:32-12:52): the GPU control read 84 t/s (STATE_WARN), so its decode rates are not valid and were re-measured above; kept for the record.

| Draft | tau | decode, t/s | d-tau vs B0 | d-decode vs B0 | acceptance | rounds |
|---|---:|---:|---|---|---:|---:|
| B0 RadixArk Q8 (base) | 3.138 | 144.3 | +0.0 % | +0.0 % | 30.6 % | 2283 |
| B4 merge IQ4_NL, borrowed head (published) | 4.011 | 180.6 | +27.8 % | +25.2 % | 43.1 % | 1810 |

### Cells on the same trunk, one pass (600 tokens)

| Draft | material | tau | decode, t/s |
|---|---|---:|---:|
| B0 RadixArk Q8 (base) | en-code (code) | 3.590 | 203.8 |
| B0 RadixArk Q8 (base) | ru-code (code) | 2.750 | 160.7 |
| B0 RadixArk Q8 (base) | en-prose (prose) | 1.920 | 118.1 |
| B0 RadixArk Q8 (base) | ru-prose (prose) | 1.910 | 112.5 |
| B4 merge IQ4_NL, borrowed head (published) | en-code (code) | 3.630 | 204.8 |
| B4 merge IQ4_NL, borrowed head (published) | ru-code (code) | 3.150 | 183.6 |
| B4 merge IQ4_NL, borrowed head (published) | en-prose (prose) | 1.890 | 117.2 |
| B4 merge IQ4_NL, borrowed head (published) | ru-prose (prose) | 1.800 | 112.3 |

First pass of the same cells (12:32, GPU control STATE_WARN - decode not valid, tau valid):

| Draft | material | tau | decode, t/s |
|---|---|---:|---:|
| B0 RadixArk Q8 (base) | en-code (code) | 3.670 | 188.5 |
| B0 RadixArk Q8 (base) | ru-code (code) | 2.800 | 150.3 |
| B0 RadixArk Q8 (base) | en-prose (prose) | 2.200 | 123.6 |
| B0 RadixArk Q8 (base) | ru-prose (prose) | 1.750 | 97.9 |
| B4 merge IQ4_NL, borrowed head (published) | en-code (code) | 3.300 | 173.9 |
| B4 merge IQ4_NL, borrowed head (published) | ru-code (code) | 2.790 | 150.1 |
| B4 merge IQ4_NL, borrowed head (published) | en-prose (prose) | 2.100 | 118.1 |
| B4 merge IQ4_NL, borrowed head (published) | ru-prose (prose) | 1.820 | 103.9 |

Pool of the first pass: tau -3.9 %, decode -2.6 % vs B0 - opposite sign to the second pass: parity.


Pool: tau +2.9 %, decode +3.8 % vs B0 (one pass, n = 4 cells; no verdict).

## Cells, kit trunk, attn_mix build (S-431, 2 restarts x 4 materials)

| Draft | tau | decode, t/s | d-tau per restart | d-decode per restart | cells below the base draft | Verdict |
|---|---:|---:|---|---|---:|---|
| B0 RadixArk Q8 (base) | 2.595 | 165.9 | -1.8 % / +1.8 % | -2.2 % / +2.2 % | 4 of 8 | NOISE / NOISE |
| B1 dari-ai Agent Q8 | 2.612 | 167.0 | +2.8 % / -1.4 % | +2.5 % / -1.2 % | 4 of 8 | NOISE / NOISE |
| B2 merge IQ4_NL + d2t head (not published) | 2.566 | 169.6 | +0.8 % / -3.0 % | +3.5 % / +0.9 % | 4 of 8 | NOISE / HINT+ |
| B3 merge Q2_KX + d2t head (not published) | 2.469 | 165.0 | -6.9 % / -2.8 % | -2.2 % / +1.1 % | 4 of 8 | HINT- / NOISE |
| B4 merge IQ4_NL, borrowed head (published) | 2.616 | 170.7 | -0.3 % / +1.9 % | +1.9 % / +3.8 % | 2 of 8 | NOISE / HINT+ |

Base draft (B0) decode by material: en-code 219.9, ru-code 171.6, en-prose 142.2, ru-prose 130.0 t/s; every delta above is relative to it.

General text: parity with the base draft on both drafts (tau within +-8 %, mixed signs = NOISE). The merge is made for tool-call trajectories and does not buy tau on prose.

## Lossless check (greedy text of the pair vs the bare trunk, same lane)

| Card | exact | near ties | common prefix | early divergences |
|---|---|---|---|---|
| iq4nl-bf16sel | 1/3 ('en-code') | 2 | en-code-2 137 chars (~34 tokens), ru-code 157 chars (~39 tokens) | 0 |
| q2kx | 1/3 ('en-code') | 2 | en-code-2 137 chars (~34 tokens), ru-code 157 chars (~39 tokens) | 0 |

The same class as every DFlash2 pair on this fork (batch verification and single-token decoding give marginally different logits; №48 of the lab notes): no early divergences, 34-39 tokens of common prefix before the first near tie.

## Memory per card (draft side, kit trunk, ctx 32k, attn_mix build)

| Card | File | Draft weights in VRAM | Draft KV | Draft compute |
|---|---:|---:|---:|---:|
| RadixArk Q8 (base) | 411 MiB | 401 | 11.2 | 64 |
| dari-ai Agent Q8 | 411 MiB | 401 | 11.2 | 64 |
| merge bf16 | 764 MiB | n/a (file size) | n/a | n/a |
| merge iq4nl-bf16sel | 398 MiB | 387 | 11.2 | 64 |
| merge q2kx | 165 MiB | n/a | n/a | n/a |

The embedding and the output head are the trunk's own (the draft has none): the card file is the whole cost. VRAM figures are the loader's buffer sizes from `-lv 4`.

## Reproducing the cards from the parents with this package

| Step | Input | Output | sha256 | Same as |
|---|---|---|---|---|
| `q4c_merge.convert` | RadixArk safetensors (`50dd263ecee4e8e8…`), template = the bf16 card | BF16 GGUF of the parent | `7cd271cc9f0bd10f` | the parent GGUF of the 17.12 build, bit for bit |
| `q4c_merge.convert` | dari-ai safetensors (`c2f9f5cf51477acd…`), template = the bf16 card | BF16 GGUF of the parent | `ce7d181bcee8607a` | the parent GGUF of the 17.12 build, bit for bit |
| `q4c_merge.convert` | quant-mind safetensors (`8cee149f1f954958…`), template = the bf16 card | BF16 GGUF of the parent | `ca93f00ccf4d15b5` | the parent GGUF of the 17.12 build, bit for bit |
| `q4c_merge.ties` | RadixArk BF16 (`7cd271cc9f0bd10f…`) + dari 0.55 + quant-mind 0.25, density 0.75 | the merged body (bf16 card) | `df2d819aee92d0d9` | the published `bf16` card (`df2d819a…`), bit for bit |
| `q4c_merge.build_cards` | merge bf16 | `DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf` | `df2d819aee92d0d9` | the published `bf16` card, bit for bit |
| `q4c_merge.build_cards` | merge bf16 | `DFlash2-Qwen4-35B-A3B-Agent-Merge-iq4nl-bf16sel.gguf` | `96ba1d58a15300b1` | the published `iq4nl-bf16sel` card, bit for bit |
| `q4c_merge.build_cards` | merge bf16 | `DFlash2-Qwen4-35B-A3B-Agent-Merge-q2kx.gguf` | `18db7074ff30abf8` | the published `q2kx` card, bit for bit |

The three published files were produced on 17.12 with the torch/gguf-py tooling of the lab; this numpy package reproduces every one of them byte for byte (18.12).

## What was tried and is not in the repository

* Reduced draft vocabulary head (`d2t`, 149k token ids, head Q4_K from the trunk's `output.weight`), isolated as B2 minus B4 (same body): decode +1.0 % / +1.4 %, tau -0.5 % / -0.5 % on agent trajectories for +156 MB of VRAM - not a lever on this trunk (S-431).
* Dual-tap training (one card for both feature sources) - not tried; the stock engine result above says a card keeps 86-88 % of its tau on the mean tap.

