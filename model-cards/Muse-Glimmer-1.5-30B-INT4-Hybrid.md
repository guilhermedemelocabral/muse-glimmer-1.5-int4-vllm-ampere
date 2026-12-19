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

| | BF16 (original) | Meta NVFP4 (evaluated weight-only)² | Meta INT4 (vendor formula, 16-bit activations) | This checkpoint |
|---|---:|---:|---:|---:|
| Size | 55.46 GiB | 16.21 GiB | 14.92 GiB | 16.64 GiB |
| Top-1 vs BF16: assistant / text / PT-BR | 100% | 94.19% / 92.17% / 91.59% | 93.76% / 90.13% / 89.74% | 93.78% / 90.57% / 90.24% |
| Perplexity vs BF16: assistant / text / PT-BR / code | 0 | +5.4% / +2.2% / +3.8% / +1.7% (code) | -2.6% / +2.6% / +2.0% / -0.3% (ns) | -3.1% / +1.8% / +1.6% / -0.6% |
| KL vs BF16: assistant / text / PT-BR | 0 | 0.0769 / 0.0492 / 0.0738 | 0.0720 / 0.0677 / 0.0867 | 0.0744 / 0.0615 / 0.0809 |
| Paired change, top-1: text / PT-BR | — | — | — | +0.44 pt / +0.50 pt |
| Paired change, perplexity: assistant / text / PT-BR | — | — | — | -0.5 pt / -0.8 pt / -0.4 pt |
| Two cards: KV pool / prose / code, tok/s | does not fit | n/m (not served on Ampere) | 3.38M / 79 / 324 (community plugin, INT8 activations) | 3.07M / 84 / 231 |
| Two cards: total tok/s at 1 / 4 / 8 / 16 requests | n/m | n/m (not served on Ampere) | 77 / 171 / 257 / 258 | 78 / 198 / 249 / 270 |
| Four cards with vision: KV pool | n/m | n/m (not served on Ampere) | n/m | 7.46M |
| Two cards: prose / code, tok/s, against INT4-vLLM (same layout, unmodified weights) | n/m | n/m (not served on Ampere) | 95 / 333 | 84 / 231 |
| GSM8K, 1,319 questions (BF16: 0.9750) | 0.9750 | n/m | 0.9727 (community plugin) | 0.9719 |

² Meta's NVFP4 targets Blackwell GPUs and does not run natively on Ampere; it was evaluated weight-only, as an RTX 3090 would run it, and was not served.

Quality: measured offline against BF16 on 48 held-out sequences of 4,096 tokens. Top-1: agreement of the most likely next token with BF16's. Perplexity: change in the real next token's negative log-likelihood ×100 (positive is worse than BF16). `(ns)`: 95% interval includes zero. Speed: one host, RTX 3090-class cards on PCIe 3.0 without NVLink, 1M-token context, seven draft tokens, FP8 KV cache on the global layers, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64); differences below about 10% are not resolved.

## Family comparison

All checkpoints of this project, next to Meta's official models. Measurements: [repository](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere).

| Model | GiB | Top-1 vs BF16: assistant / text / PT-BR | Perplexity vs BF16: assistant / text / PT-BR | KL vs BF16: assistant / text / PT-BR | GSM8K | 2× RTX 3090: prose / code, tok/s | 4× RTX 3090: prose / code, tok/s |
|---|---:|---|---|---|---:|---|---|
| [Meta BF16 (original)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55.46 | 100% | 0 | 0 | 0.9750 | does not fit | 34–35 / 103¹ |
| [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (evaluated weight-only)² | 16.21 | 94.19% / 92.17% / 91.59% | +5.4% / +2.2% / +3.8% | 0.0769 / 0.0492 / 0.0738 | n/m | n/m | n/m |
| [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (vendor formula, 16-bit activations) | 14.92 | 93.76% / 90.13% / 89.74% | -2.6% / +2.6% / +2.0% | 0.0720 / 0.0677 / 0.0867 | 0.9727 (community plugin) | 79 / 324 (community plugin, INT8 activations) | n/m |
| [Muse-Glimmer-1.5-30B-INT4-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM) | 15.51 | 93.79% / 90.21% / 89.85% | -2.6% / +2.7% / +2.1% | 0.0720 / 0.0683 / 0.0877 | not measured | 95 / 333 | 82–83 / 203 |
| **[Muse-Glimmer-1.5-30B-INT4-Hybrid](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-Hybrid)** (this checkpoint) | 16.64 | 93.78% / 90.57% / 90.24% | -3.1% / +1.8% / +1.6% | 0.0744 / 0.0615 / 0.0809 | 0.9719 (4 cards) | 84 / 231 | 74–104 / 193 |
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
