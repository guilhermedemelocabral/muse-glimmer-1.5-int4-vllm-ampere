---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
pipeline_tag: image-text-to-text
tags:
- vllm
- quantized
- rtx-3090
---

# Muse Glimmer 1.5 30B — W6

> Community build, **not released by, endorsed by or affiliated with Meta.** Weights derive from Meta's Muse Glimmer 1.5 30B (Apache-2.0); Meta's usage policy applies (`USAGE_POLICY.md`).

A post-training quantization of the BF16 model with every MLP in 6 bits: perplexity no worse than BF16 on any slice measured, at 42% of its size.

Code, patches, recipes and every measurement behind this card: https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere

## Against the original

| | BF16 (original) | Meta INT4 | This checkpoint |
|---|---:|---:|---:|
| Size | 55.46 GiB | 14.92 GiB | 23.47 GiB |
| Top-1 vs BF16: assistant / text / PT-BR | 100% | 93.76% / 90.13% / 89.74% | 98.15% / 97.67% / 97.39% |
| Perplexity vs BF16: assistant / text / PT-BR | 0 | -2.6% / +2.6% / +2.0% | -0.3% / +0.2% (ns) / 0.0% (ns) |
| Four cards with vision: KV pool | 1.31M¹ | 7.75M (INT4-vLLM) | 6.62M |
| Four cards: prose / code, tok/s (short probe) | 34–35 / 103¹ | 82–83 / 203 (INT4-vLLM) | 72–81 / 178 |
| GSM8K, 1,319 questions | 0.9750 | 0.9727 | 0.9735 |
| Four cards: prefill at 8K / 131K tokens | n/m | n/m | 2,555 / 2,739 tok/s |

¹ BF16 measured with fifteen draft tokens, a BF16 KV cache and no vision tower: not directly comparable.

Quality: measured offline against BF16 on 48 held-out sequences of 4,096 tokens. Top-1: agreement of the most likely next token with BF16's. Perplexity: change in the real next token's negative log-likelihood ×100 (positive is worse than BF16). `(ns)`: 95% interval includes zero. Speed: one host, RTX 3090-class cards on PCIe 3.0 without NVLink, 1M-token context, seven draft tokens, FP8 KV cache on the global layers, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64); differences below about 10% are not resolved.

## How it was made

Every MLP in 6 bits, group 128 (round-to-nearest on layers 0–25, SignRound on layers 26–51), served by vLLM's Humming kernel; attention, embedding, output head and vision tower in 8 bits (Marlin).

**Calibration data.** The tuned tensors were calibrated on the pinned sources listed in the repository's `data/sources-spec.json`: Portuguese instructions, Wikipedia and FineWeb-2 in Portuguese, NVIDIA's agentic, code, math and science sets, Tülu 3, FineWeb-Edu and Chinese Wikipedia. They include `dominguesm/Canarim-Instruct-PTBR-Dataset` (CC-BY-NC-4.0) and Wikipedia (CC-BY-SA-3.0, GFDL); check those licences before commercial use. Only the MLPs of layers 26–51 were tuned.

## Serving

vLLM `0.35.0rc1.dev909+gebf0f0c00` with patches `0001` and `0002` of the repository above; `0003` (host-memory all-reduce) was used for the speeds. 

```bash
vllm serve <this folder> --dtype bfloat16 --tensor-parallel-size 2 [--pipeline-parallel-size 2] \
    --max-model-len 1048576 --gpu-memory-utilization 0.95 --enable-prefix-caching \
    --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
    --speculative-config '{"method":"dflash","model":"<drafter>","num_speculative_tokens":7}' \
    --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --enable-auto-tool-choice
```

Drafter: Meta's [`Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).

## Limits

- No writing-quality test in any language; GSM8K is English arithmetic near its ceiling.
- Vision checked on 24 synthetic images only.
- Speeds: one server start per configuration.

## Changes from the original files

Every decoder projection, the embedding, the output head and the vision projections are re-quantized from `meta-models/Muse-Glimmer-1.5-30B`; norms, biases and the other vision tensors are unchanged.
