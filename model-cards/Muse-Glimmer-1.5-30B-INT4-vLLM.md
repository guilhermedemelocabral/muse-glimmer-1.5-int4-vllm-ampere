---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
pipeline_tag: image-text-to-text
tags:
- vllm
- quantized
- rtx-3090
---

# Muse Glimmer 1.5 30B — INT4-vLLM

> Community build, **not released by, endorsed by or affiliated with Meta.** Weights derive from Meta's Muse Glimmer 1.5 30B (Apache-2.0); Meta's usage policy applies (`USAGE_POLICY.md`).

Meta's quantization-aware-trained INT4 checkpoint with its 4-bit codes and offsets untouched, re-laid-out so vLLM serves it with its own Marlin kernels (text, vision tower and drafter) instead of a custom reader. It runs 16-bit activations; Meta trained the model with INT8 activations.

Code, patches, recipes and every measurement behind this card: https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere

## Against the original

| | BF16 (original) | Meta NVFP4 (evaluated weight-only)² | Meta INT4 (vendor formula, 16-bit activations) | This checkpoint |
|---|---:|---:|---:|---:|
| Size | 55.46 GiB | 16.21 GiB | 14.92 GiB | 15.51 GiB |
| Top-1 vs BF16: assistant / text / PT-BR | 100% | 94.19% / 92.17% / 91.59% | 93.76% / 90.13% / 89.74% | 93.79% / 90.21% / 89.85% |
| Perplexity vs BF16: assistant / text / PT-BR / code | 0 | +5.4% / +2.2% / +3.8% / +1.7% (code) | -2.6% / +2.6% / +2.0% / -0.3% (ns) | -2.6% / +2.7% / +2.1% / -0.4% (ns) |
| KL vs BF16: assistant / text / PT-BR | 0 | 0.0769 / 0.0492 / 0.0738 | 0.0720 / 0.0677 / 0.0867 | 0.0720 / 0.0683 / 0.0877 |
| Paired change, top-1: text / PT-BR | — | — | — | +0.07 pt (ns) / +0.11 pt |
| Paired change, perplexity: assistant / text / PT-BR | — | — | — | 0.0 pt (ns) / 0.0 pt (ns) / +0.1 pt (ns) |
| Two cards: KV pool / prose / code, tok/s | does not fit | n/m (not served on Ampere) | 3.38M / 79 / 324 (community plugin, INT8 activations) | 3.23M / 95 / 333 |
| Two cards: total tok/s at 1 / 4 / 8 / 16 requests | n/m | n/m (not served on Ampere) | 77 / 171 / 257 / 258 | 81 / 206 / 252 / 269 |
| Four cards with vision: KV pool | n/m | n/m (not served on Ampere) | n/m | 7.75M |
| Vision check (24 images) | n/m | n/m (not served on Ampere) | n/m | 21/24 (2 cards and 4 cards) |
| GSM8K, 1,319 questions | 0.9750 | n/m | 0.9727 (community plugin) | not measured |

² Meta's NVFP4 targets Blackwell GPUs and does not run natively on Ampere; it was evaluated weight-only, as an RTX 3090 would run it, and was not served.

Quality: measured offline against BF16 on 48 held-out sequences of 4,096 tokens. Top-1: agreement of the most likely next token with BF16's. Perplexity: change in the real next token's negative log-likelihood ×100 (positive is worse than BF16). `(ns)`: 95% interval includes zero. Speed: one host, RTX 3090-class cards on PCIe 3.0 without NVLink, 1M-token context, seven draft tokens, FP8 KV cache on the global layers, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64); differences below about 10% are not resolved.

## Family comparison

All checkpoints of this project, next to Meta's official models. Measurements: [repository](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere).

| Model | GiB | Top-1 vs BF16: assistant / text / PT-BR | Perplexity vs BF16: assistant / text / PT-BR | KL vs BF16: assistant / text / PT-BR | GSM8K | 2× RTX 3090: prose / code, tok/s | 4× RTX 3090: prose / code, tok/s |
|---|---:|---|---|---|---:|---|---|
| [Meta BF16 (original)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55.46 | 100% | 0 | 0 | 0.9750 | does not fit | 34–35 / 103¹ |
| [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (evaluated weight-only)² | 16.21 | 94.19% / 92.17% / 91.59% | +5.4% / +2.2% / +3.8% | 0.0769 / 0.0492 / 0.0738 | n/m | n/m | n/m |
| [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (vendor formula, 16-bit activations) | 14.92 | 93.76% / 90.13% / 89.74% | -2.6% / +2.6% / +2.0% | 0.0720 / 0.0677 / 0.0867 | 0.9727 (community plugin) | 79 / 324 (community plugin, INT8 activations) | n/m |
| **[Muse-Glimmer-1.5-30B-INT4-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM)** (this checkpoint) | 15.51 | 93.79% / 90.21% / 89.85% | -2.6% / +2.7% / +2.1% | 0.0720 / 0.0683 / 0.0877 | not measured | 95 / 333 | 82–83 / 203 |
| [Muse-Glimmer-1.5-30B-INT4-Hybrid](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-Hybrid) | 16.64 | 93.78% / 90.57% / 90.24% | -3.1% / +1.8% / +1.6% | 0.0744 / 0.0615 / 0.0809 | 0.9719 (4 cards) | 84 / 231 | 74–104 / 193 |
| [Muse-Glimmer-1.5-30B-W4](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4) | 16.99 | 95.14% / 92.67% / 92.45% | +0.6% / +2.0% / +1.5% | 0.0615 / 0.0430 / 0.0606 | 0.9727 (2 cards) | 99 / 277 | 80–84 / 237 |
| [Muse-Glimmer-1.5-30B-W4W6](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4W6) | 18.38 | 95.76% / 94.10% / 93.80% | 0.0% (ns) / +1.1% / +0.7% | 0.0506 / 0.0295 / 0.0470 | 0.9712 | n/m | 78–81 / 198 |
| [Muse-Glimmer-1.5-30B-W6](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W6) | 23.47 | 98.15% / 97.67% / 97.39% | -0.3% / +0.2% (ns) / 0.0% (ns) | 0.0175 / 0.0089 / 0.0161 | 0.9735 | n/m | 72–81 / 178 |
| [Muse-Glimmer-1.5-30B-W8](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W8) | 29.39 | 98.93% / 98.68% / 98.50% | +0.1% (ns) / 0.0% (ns) / 0.0% (ns) | 0.0083 / 0.0041 / 0.0079 | 0.9750³ | n/m | 61–64 / 126 |
| [Muse-Glimmer-1.5-30B-INT4-assistant-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM) (drafter) | 1.67 | — | — | — | — | 1.78 tokens per step with INT4-vLLM | — |

KL: mean KL divergence from the BF16 model's next-token distribution (lower is closer to BF16). Quality columns: offline, against BF16, on the same held-out positions as above. GSM8K: 1,319 questions, one run per checkpoint.

¹ BF16 on four cards was measured in an earlier session with fifteen draft tokens, a BF16 KV cache and no vision tower: not directly comparable.
² Meta's NVFP4 targets Blackwell GPUs and does not run natively on Ampere; it was evaluated weight-only, as an RTX 3090 would run it, and was not served.
³ W8's GSM8K run used the same text weights with the BF16 vision tower.

Speeds: single-request decode with the DFlash-2 drafter, prose / code. **2× RTX 3090** (tensor parallel 2, text only): mean of three generations per type. **4× RTX 3090** (tensor parallel 2 × pipeline parallel 2, vision loaded): shorter probe with other prompts (two sampled prose generations, one sampled code generation). The two speed columns are **not comparable with each other**; compare rows within a column. `n/m`: not measured.

## Long context

Server configured for a 1M-token context; two cards, tensor parallel 2, text only; FP8 KV cache on the global-attention layers, seven draft tokens for a single request. One request grown from 8K to 996K tokens, cold cache, measured 2026-12-20. The method, the exact server options and the other checkpoints are in the repository's README, section [Long context](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere#long-context). The KV pool is about 1% smaller than in the table above because these servers also set a draft schedule by number of running requests.

KV pool 3,187,746 tokens.

| Request, tokens | Cold prefill of the new segment, tok/s | Time to first token, cumulative, s | Prose, tok/s | Code, tok/s | Facts retrieved | Updated facts | Copy, top-1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.3K | 1,849 | 5 | 83 | 149 |  |  |  |
| 31K | 1,764 | 17 | 80 | 125 |  |  |  |
| 129K | 1,518 | 82 | 72 | 120 | 16/16 | 2/2 | 99.5% (1) |
| 262K | 1,198 | 193 | 67 | 102 |  |  |  |
| 523K | 885 | 488 | 56 | 74 | 32/32 | 4/4 | 99.5% (3) |
| 786K | 660 | 887 | 54 | 63 |  |  |  |
| 996K | 534 | 1,280 | 48 | 63 | 61/64 | 7/8 | 99.6% (6) |

Copy, top-1: share of tokens right when repeating passages that appear once in the document (number of passages in brackets). The quality columns are retrieval of single facts and verbatim copy, not reasoning over a long context; one document, one run. The prose and code prompts here ask about the document and are not the ones behind the speeds above.

## How it was made

Each weight `(q + offset) * scale` (4-bit codes, group 256, fractional offset) is stored as the same codes read as signed, the scale repeated to two groups of 128, and `corr = (8 + offset) * scale` per group; patch `0001` adds `group_sum(x) @ corr.T`. With float32 scales this reproduces Meta's formula to 2.8e-08; vLLM keeps the scales in BF16: relative weight error (norm) at most 0.33%, largest single-weight error 0.37% of the module's largest weight. Norms and all other tensors are Meta's.



## Serving

vLLM `0.35.0rc1.dev909+gebf0f0c00` with patches `0001` and `0002` of the repository above; `0003` (host-memory all-reduce) was used for the speeds. Tensor parallel 1 or 2 (the offset groups must not be split); for four cards add `--pipeline-parallel-size 2`.

```bash
vllm serve <this folder> --dtype bfloat16 --tensor-parallel-size 2 [--pipeline-parallel-size 2] \
    --max-model-len 1048576 --gpu-memory-utilization 0.95 --enable-prefix-caching \
    --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
    --speculative-config '{"method":"dflash","model":"<drafter>","num_speculative_tokens":7}' \
    --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --enable-auto-tool-choice
```

Drafter: `Muse-Glimmer-1.5-30B-INT4-assistant-vLLM` (Meta's INT4 drafter in the same layout).

## Limits

- No writing-quality test in any language; GSM8K is English arithmetic near its ceiling.
- Vision checked on 24 synthetic images only.
- Speeds: one server start per configuration.
- Long context: one document and one run; retrieval of single facts and verbatim copy only, no reasoning over a long context.

## Changes from the original files

The 4-bit codes and offsets are Meta's. Layout: codes as int32 words, scales cast to BF16 (at most 0.33% relative weight error) and repeated, offsets replaced by `weight_offset_corr`; vision query/key codes widened to 8 bits to share a fused layer with the 8-bit value projection; `config.json` carries a compressed-tensors `quantization_config`.
