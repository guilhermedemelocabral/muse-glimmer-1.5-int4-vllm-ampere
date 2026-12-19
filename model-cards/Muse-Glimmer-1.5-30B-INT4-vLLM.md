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

| | Meta INT4 (vendor formula, 16-bit activations) | This checkpoint |
|---|---:|---:|
| Size | 14.92 GiB | 15.51 GiB |
| Top-1 vs BF16: assistant / text / PT-BR | 93.76% / 90.13% / 89.74% | 93.79% / 90.21% / 89.85% |
| Perplexity vs BF16: assistant / text / PT-BR / code | -2.6% / +2.6% / +2.0% / -0.3% (ns) | -2.6% / +2.7% / +2.1% / -0.4% (ns) |
| Paired change, top-1: text / PT-BR | — | +0.07 pt (ns) / +0.11 pt |
| Paired change, perplexity: assistant / text / PT-BR | — | 0.0 pt (ns) / 0.0 pt (ns) / +0.1 pt (ns) |
| Two cards: KV pool / prose / code, tok/s | 3.38M / 79 / 324 (community plugin, INT8 activations) | 3.23M / 95 / 333 |
| Two cards: total tok/s at 1 / 4 / 8 / 16 requests | 77 / 171 / 257 / 258 | 81 / 206 / 252 / 269 |
| Four cards with vision: KV pool | n/m | 7.75M |
| Vision check (24 images) | n/m | 21/24 (2 cards and 4 cards) |

Quality: measured offline against BF16 on 48 held-out sequences of 4,096 tokens. Top-1: agreement of the most likely next token with BF16's. Perplexity: change in the real next token's negative log-likelihood ×100 (positive is worse than BF16). `(ns)`: 95% interval includes zero. Speed: one host, RTX 3090-class cards on PCIe 3.0 without NVLink, 1M-token context, seven draft tokens, FP8 KV cache on the global layers, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64); differences below about 10% are not resolved.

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

## Changes from the original files

The 4-bit codes and offsets are Meta's. Layout: codes as int32 words, scales cast to BF16 (at most 0.33% relative weight error) and repeated, offsets replaced by `weight_offset_corr`; vision query/key codes widened to 8 bits to share a fused layer with the 8-bit value projection; `config.json` carries a compressed-tensors `quantization_config`.
