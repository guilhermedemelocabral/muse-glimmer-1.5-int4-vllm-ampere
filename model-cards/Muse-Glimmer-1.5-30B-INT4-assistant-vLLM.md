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

## Changes from the original files

The 4-bit codes and offsets are Meta's. Layout: codes as int32 words, scales cast to BF16 and repeated, offsets replaced by `weight_offset_corr`; `config.json` carries a compressed-tensors `quantization_config`.
