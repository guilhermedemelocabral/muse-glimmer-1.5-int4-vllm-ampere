---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
tags:
- vllm
- dflash
---

# Muse Glimmer 1.5 30B — INT4 DFlash-2 drafter for vLLM

> Community build, **not released by, endorsed by or affiliated with Meta.** Weights derive from Meta's Muse Glimmer 1.5 30B (Apache-2.0); Meta's usage policy applies (`USAGE_POLICY.md`).

Meta's INT4 drafter with its 4-bit codes and offsets untouched, re-laid-out like `Muse-Glimmer-1.5-30B-INT4-vLLM` so vLLM loads it with Marlin instead of a custom reader (36 matrices; scales repeated to groups of 128; fractional offsets stored as `weight_offset_corr`). Needs patch `0001` of https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere.

Use it as the drafter of INT4-vLLM or INT4-Hybrid. With seven draft tokens on two cards against INT4-vLLM it gave 1.78 tokens per step on prose; Meta's drafter and target through the community plugin, same session: 1.72.

## Against the original drafters

| | Size |
|---|---:|
| [Meta INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | 1.63 GiB |
| **This drafter** (same 4-bit codes, INT4-vLLM layout) | 1.67 GiB |
| [Meta NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | 1.74 GiB |

Size: GiB of the `.safetensors` file. The extra 0.04 GiB over Meta's INT4 drafter comes from the layout (scales repeated to the kernel's group, offsets stored as float32 corrections), as in INT4-vLLM.

**Which drafter for which checkpoint.** INT4-vLLM and INT4-Hybrid use this drafter; W4, W4W6, W6 and W8 use Meta's NVFP4 assistant. Short probe on two cards, seven draft tokens, indicative only (two sampled prose generations and one sampled code generation), prose / code tok/s:

| Target | With Meta INT4 drafter | With Meta NVFP4 drafter |
|---|---|---|
| Meta INT4 (community plugin) | 74–122 / 164 | 59–60 / 154 |
| W4 | 80–89 / 203 | 87–88 / 224 |

## Family comparison

All checkpoints of this project, next to Meta's official models. Measurements: [repository](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere).

| Model | GiB | Top-1 vs BF16: assistant / text / PT-BR | Perplexity vs BF16: assistant / text / PT-BR | KL vs BF16: assistant / text / PT-BR | GSM8K | 2× RTX 3090: prose / code, tok/s | 4× RTX 3090: prose / code, tok/s |
|---|---:|---|---|---|---:|---|---|
| [Meta BF16 (original)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55.46 | 100% | 0 | 0 | 0.9750 | does not fit | 34–35 / 103¹ |
| [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (evaluated weight-only)² | 16.21 | 94.19% / 92.17% / 91.59% | +5.4% / +2.2% / +3.8% | 0.0769 / 0.0492 / 0.0738 | n/m | n/m | n/m |
| [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (vendor formula, 16-bit activations) | 14.92 | 93.76% / 90.13% / 89.74% | -2.6% / +2.6% / +2.0% | 0.0720 / 0.0677 / 0.0867 | 0.9727 (community plugin) | 79 / 324 (community plugin, INT8 activations) | n/m |
| [Muse-Glimmer-1.5-30B-INT4-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM) | 15.51 | 93.79% / 90.21% / 89.85% | -2.6% / +2.7% / +2.1% | 0.0720 / 0.0683 / 0.0877 | not measured | 95 / 333 | 82–83 / 203 |
| [Muse-Glimmer-1.5-30B-INT4-Hybrid](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-Hybrid) | 16.64 | 93.78% / 90.57% / 90.24% | -3.1% / +1.8% / +1.6% | 0.0744 / 0.0615 / 0.0809 | 0.9719 (4 cards) | 84 / 231 | 74–104 / 193 |
| [Muse-Glimmer-1.5-30B-W4](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4) | 16.99 | 95.14% / 92.67% / 92.45% | +0.6% / +2.0% / +1.5% | 0.0615 / 0.0430 / 0.0606 | 0.9727 (2 cards) | 99 / 277 | 80–84 / 237 |
| [Muse-Glimmer-1.5-30B-W4W6](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4W6) | 18.38 | 95.76% / 94.10% / 93.80% | 0.0% (ns) / +1.1% / +0.7% | 0.0506 / 0.0295 / 0.0470 | 0.9712 | n/m | 78–81 / 198 |
| [Muse-Glimmer-1.5-30B-W6](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W6) | 23.47 | 98.15% / 97.67% / 97.39% | -0.3% / +0.2% (ns) / 0.0% (ns) | 0.0175 / 0.0089 / 0.0161 | 0.9735 | n/m | 72–81 / 178 |
| [Muse-Glimmer-1.5-30B-W8](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W8) | 29.39 | 98.93% / 98.68% / 98.50% | +0.1% (ns) / 0.0% (ns) / 0.0% (ns) | 0.0083 / 0.0041 / 0.0079 | 0.9750³ | n/m | 61–64 / 126 |
| [Muse-Glimmer-1.5-30B-INT4-assistant-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM) (this drafter) | 1.67 | — | — | — | — | 1.78 tokens per step with INT4-vLLM | — |

KL: mean KL divergence from the BF16 model's next-token distribution (lower is closer to BF16). Quality columns: offline, against BF16, on the same held-out positions as above. GSM8K: 1,319 questions, one run per checkpoint.

¹ BF16 on four cards was measured in an earlier session with fifteen draft tokens, a BF16 KV cache and no vision tower: not directly comparable.
² Meta's NVFP4 targets Blackwell GPUs and does not run natively on Ampere; it was evaluated weight-only, as an RTX 3090 would run it, and was not served.
³ W8's GSM8K run used the same text weights with the BF16 vision tower.

Speeds: single-request decode with the DFlash-2 drafter, prose / code. **2× RTX 3090** (tensor parallel 2, text only): mean of three generations per type. **4× RTX 3090** (tensor parallel 2 × pipeline parallel 2, vision loaded): shorter probe with other prompts (two sampled prose generations, one sampled code generation). The two speed columns are **not comparable with each other**; compare rows within a column. `n/m`: not measured.

## Changes from the original files

The 4-bit codes and offsets are Meta's. Layout: codes as int32 words, scales cast to BF16 and repeated, offsets replaced by `weight_offset_corr`; `config.json` carries a compressed-tensors `quantization_config`.
