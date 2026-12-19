---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
pipeline_tag: image-text-to-text
tags:
- vllm
- quantized
- rtx-3090
---

# Muse Glimmer 1.5 30B — INT4-Hybrid

> Community build, **not released by, endorsed by or affiliated with Meta.** Weights derive from Meta's Muse Glimmer 1.5 30B (Apache-2.0); Meta's usage policy applies (`USAGE_POLICY.md`).

Meta's INT4 checkpoint in the INT4-vLLM layout, with the output head restored to 8 bits and the MLPs of layers 46–51 restored to 6 bits from the BF16 model. Lower perplexity than Meta's INT4 on every slice and higher agreement with BF16 on text and Portuguese; GSM8K ties. Slower than INT4-vLLM: Meta's drafter, trained against the unmodified INT4, is accepted less, and each step reads 1.1 GiB more.

Code, patches, recipes and every measurement behind this card: https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere

## Against the original

| | Meta INT4 (vendor formula, 16-bit activations) | This checkpoint |
|---|---:|---:|
| Size | 14.92 GiB | 16.64 GiB |
| Top-1 vs BF16: assistant / text / PT-BR | 93.76% / 90.13% / 89.74% | 93.78% / 90.57% / 90.24% |
| Perplexity vs BF16: assistant / text / PT-BR / code | -2.6% / +2.6% / +2.0% / -0.3% (ns) | -3.1% / +1.8% / +1.6% / -0.6% |
| Paired change, top-1: text / PT-BR | — | +0.44 pt / +0.50 pt |
| Paired change, perplexity: assistant / text / PT-BR | — | -0.5 pt / -0.8 pt / -0.4 pt |
| Two cards: KV pool / prose / code, tok/s | 3.38M / 79 / 324 (community plugin, INT8 activations) | 3.07M / 84 / 231 |
| Two cards: total tok/s at 1 / 4 / 8 / 16 requests | 77 / 171 / 257 / 258 | 78 / 198 / 249 / 270 |
| Four cards with vision: KV pool | n/m | 7.46M |
| Two cards: prose / code, tok/s, against INT4-vLLM (same layout, unmodified weights) | 95 / 333 | 84 / 231 |
| GSM8K, 1,319 questions (BF16: 0.9750) | 0.9727 (community plugin) | 0.9719 |

Quality: measured offline against BF16 on 48 held-out sequences of 4,096 tokens. Top-1: agreement of the most likely next token with BF16's. Perplexity: change in the real next token's negative log-likelihood ×100 (positive is worse than BF16). `(ns)`: 95% interval includes zero. Speed: one host, RTX 3090-class cards on PCIe 3.0 without NVLink, 1M-token context, seven draft tokens, FP8 KV cache on the global layers, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64); differences below about 10% are not resolved.

## How it was made

1. Meta's INT4 re-laid-out as in INT4-vLLM.
2. `lm_head`: 8 bits, group 128, round-to-nearest from BF16.
3. MLPs of layers 46–51: 6 bits, group 128, tuned with SignRound (200 iterations) against the BF16 block outputs, served by vLLM's Humming kernel.
4. Norms, attention, all other MLPs, embedding and vision tower: Meta's INT4.

Wider recovery was measured and rejected: restoring the MLPs of layers 26–51 erases the INT4's lower chat perplexity, and restoring the late attention raises text perplexity.

**Calibration data.** The tuned tensors were calibrated on the pinned sources listed in the repository's `data/sources-spec.json`: Portuguese instructions, Wikipedia and FineWeb-2 in Portuguese, NVIDIA's agentic, code, math and science sets, Tülu 3, FineWeb-Edu and Chinese Wikipedia. They include `dominguesm/Canarim-Instruct-PTBR-Dataset` (CC-BY-NC-4.0) and Wikipedia (CC-BY-SA-3.0, GFDL); check those licences before commercial use.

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

`lm_head` and `model.language_model.layers.{46..51}.mlp.*` are replaced by tensors made from `meta-models/Muse-Glimmer-1.5-30B`; everything else is Meta's INT4, re-laid-out as in INT4-vLLM.
