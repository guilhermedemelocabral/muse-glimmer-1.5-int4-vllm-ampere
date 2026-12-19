# Muse Glimmer 1.5 30B on RTX 3090s with vLLM

Tools, quantization recipes and measurements for serving Meta's Muse Glimmer 1.5 30B on 24 GB Ampere cards (RTX 3090) with vLLM, on two or four cards, with a 1M-token context:

1. **INT4-vLLM**: Meta's official INT4 checkpoint re-laid-out so vLLM serves it with the kernels it already ships (Marlin) instead of a custom reader. The 4-bit codes are reused byte for byte. It covers the language model, the vision tower and the DFlash-2 drafter, and needs two small vLLM patches (`vllm-patch/0001`, 63 added lines; `0002`, 10).
2. **INT4-Hybrid**: Meta's INT4 with the output head restored to 8 bits and the MLPs of the last six layers restored to 6 bits from the BF16 weights. Lower perplexity than Meta's INT4 on every slice and higher agreement with BF16 on text and Portuguese; slower with Meta's drafter.
3. **Post-training recipes from the BF16 model**: W8, W6, W4W6 and W4 (the names give the weight bits; with its vision tower also in 4 bits, W4 is the size of Meta's NVFP4 package).
4. The measurements behind every number below, the scripts that produced them, and the vLLM patches used.

**This repository holds no weights.** INT4-vLLM is built from Meta's INT4 package with a CPU-only conversion (see [Reproduce](#reproduce)); the other checkpoints also need the BF16 model and GPU time for tuning. One model card per checkpoint is in `model-cards/`.

**Published checkpoints** on Hugging Face (account [GuilhermeCBR](https://huggingface.co/GuilhermeCBR)); each repository carries its model card, licence and usage policy:

| Checkpoint | Hugging Face | Download size |
|---|---|---:|
| INT4-vLLM | [GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM) | 15.54 GiB |
| INT4-Hybrid | [GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-Hybrid](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-Hybrid) | 16.67 GiB |
| W4 | [GuilhermeCBR/Muse-Glimmer-1.5-30B-W4](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4) | 17.02 GiB |
| W4W6 | [GuilhermeCBR/Muse-Glimmer-1.5-30B-W4W6](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4W6) | 18.41 GiB |
| W6 | [GuilhermeCBR/Muse-Glimmer-1.5-30B-W6](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W6) | 23.49 GiB |
| W8 | [GuilhermeCBR/Muse-Glimmer-1.5-30B-W8](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W8) | 29.42 GiB |
| INT4 drafter (DFlash-2) | [GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM) | 1.67 GiB |

Download size is the whole repository. The tables below give the size of the `.safetensors` weights (0.03 GiB less for the six main checkpoints).

All measurements come from one host with four RTX 3090-class cards on PCIe 3.0, without NVLink or peer-to-peer access, power-limited. This project is not affiliated with Meta or with the vLLM project.

**How to read the tables.** *Top-1*: how often the checkpoint's most likely next token matches BF16's. *Perplexity*: the change in the real next token's negative log-likelihood against BF16, times 100 (about the relative change in perplexity; positive is worse, negative better than BF16). *KL*: mean KL divergence from the BF16 model's next-token distribution (lower is closer to BF16). *(ns)*: the 95% interval includes zero. *PT-BR*: Brazilian Portuguese. *KV pool*: tokens of KV cache vLLM allocates. *Total tok/s*: output tokens per second summed over concurrent requests. *n/m*: not measured. *Vendor formula*: Meta's documented dequantization of its INT4 package, `(q + offset) * scale`. *Drafter*: the small DFlash-2 model that proposes tokens for the main model to verify (speculative decoding). The *community plugin* is [tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090), which serves Meta's INT4 package with its own kernels.

## Against the originals

### Meta's INT4 and what we derive from it (two cards)

Two cards (`--tensor-parallel-size 2`, text only), 1M-token context, seven draft tokens, FP8 KV cache on the 13 global-attention layers, host-memory all-reduce, Meta's recommended sampling (temperature 1.0, top_p 0.95, top_k 64). One server start per row, same session, same pair of cards. Prose and code: single-request decode speed, mean of three generations (range in brackets). Quality is measured offline against BF16 ([Quality](#quality)).

| Checkpoint | GiB | Top-1, text | Perplexity: assistant / text / PT-BR | Prose, tok/s (range) | Code, tok/s (range) | Total tok/s at 4 requests | KV pool, tokens | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Meta INT4 through the community plugin¹ | 14.92 | 89.00% | -2.5% / +3.3% / +2.1% | 79 (76–85) | 324 (260–366) | 171 | 3.38M | 0.9727 |
| **INT4-vLLM** (same weights) | 15.51 | 90.21% | -2.6% / +2.7% / +2.1% | 95 (90–103) | 333 (314–357) | 206 | 3.23M | n/m |
| INT4 + MLP 46–51 in 6 bits | 16.03 | 90.36% | -2.9% / +2.3% / +2.2% | 88 (87–91) | 261 (225–326) | 197 | 3.14M | n/m |
| **INT4-Hybrid** (+ output head in 8 bits) | 16.64 | 90.57% | -3.1% / +1.8% / +1.6% | 84 (79–86) | 231 (207–254) | 198 | 3.07M | 0.9719 (4 cards) |
| **W4** (from BF16) | 16.99 | 92.67% | +0.6% / +2.0% / +1.5% | 99 (88–116) | 277 (219–318) | 210 | 3.11M | 0.9727 |

¹ The plugin runs Meta's INT4 with INT8 activations, as Meta trained it; its quality columns are the vendor formula with INT8 activations. INT4-vLLM runs 16-bit activations.

- **INT4-vLLM against the plugin, same weights.** Quality: INT4-vLLM reproduces the vendor formula with 16-bit activations (paired top-1 +0.03 pt (ns) on assistant, +0.07 pt (ns) on text; perplexity 0.0 pt (ns), 0.0 pt (ns)). Against the plugin's INT8-activation arithmetic it is closer to BF16: top-1 +1.21 pt, perplexity -0.6 pt on text. Served, on 724 positions: plugin 90.9% and 90.8%, INT4-vLLM 91.3% and 91.4% (one value per server start). Speed: single-request prose decode +20% (the three generations of each do not overlap), steady-state decode rate (tokens per step ÷ time per step) +12% (time per step -8%, tokens per step +3%), code +3% (ranges overlap); total throughput +6% / +20% / -2% / +4% at 1 / 4 / 8 / 16 requests; KV pool -4%; cold prefill -8% (5.6K tokens) and -9% (88K). Size +0.59 GiB (scales repeated to the kernel's group, offsets stored in float32). Speed differences below about 10% are not resolved with three generations per arm.
- **INT4-Hybrid against Meta's INT4**, paired: perplexity -0.5 pt (assistant), -0.8 pt (text), -0.4 pt (PT-BR), -0.3 pt (code); top-1 +0.44 pt (text), +0.50 pt (PT-BR); GSM8K ties; +1.13 GiB over INT4-vLLM. The cost: -12% on prose and -31% on code against INT4-vLLM. On prose, two causes of about equal size: tokens per step -5% (Meta's drafter was trained against the unmodified INT4 and is accepted less) and time per step +6% (1.1 GiB more to read per token). Code was not broken down. At 8 and 16 requests the difference is within a few percent.
- **W4 against Meta's NVFP4**, evaluated weight-only (as an RTX 3090 would run it; the NVFP4 package was not served), paired: top-1 +0.95 pt (assistant), +0.50 pt (text), +0.87 pt (PT-BR); perplexity -4.9 pt, -0.2 pt (ns), -2.4 pt. W4 is 16.99 GiB with an 8-bit vision tower, 16.21 GiB with a 4-bit one; the NVFP4 package is 16.21 GiB.
- **GSM8K** ties everywhere: against BF16 (0.9750), the questions only one side gets right split 7 to 4 for W4 and 9 to 5 for INT4-Hybrid; two runs of one checkpoint differ on 4 questions.

### Post-training checkpoints from BF16 (four cards)

Four cards (`--tensor-parallel-size 2 --pipeline-parallel-size 2`), vision loaded, otherwise the same settings. Speeds here come from a shorter probe with other prompts (two sampled prose generations, range shown, and one sampled code generation), so they are **not comparable with the two-card table**; compare rows within a table.

| Checkpoint | GiB | Top-1 / perplexity vs BF16, text | KV pool, tokens | Prose, tok/s | Code, tok/s | Served top-1 vs BF16 (724 positions) | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 (original)² | 55.46 | 100% / 0 | 1.31M | 34–35 | 103 | 98.8% | 0.9750 |
| **W8** | 29.39 | 98.68% / 0.0% (ns) | 5.82M | 61–64 | 126 | 98.1% | 0.9750 |
| **W6** | 23.47 | 97.67% / +0.2% (ns) | 6.62M | 72–81 | 178 | 97.5% | 0.9735 |
| **W4W6** | 18.38 | 94.10% / +1.1% | 7.20M | 78–81 | 198 | 94.9% | 0.9712 |
| **W4** | 16.99 | 92.67% / +2.0% | 7.54M | 80–84 | 237 | n/m | 0.9727 (2 cards) |
| **INT4-vLLM** | 15.51 | 90.21% / +2.7% | 7.75M | 82–83 | 203 | 91.7% | n/m |
| **INT4-Hybrid** | 16.64 | 90.57% / +1.8% | 7.46M | 74–104 | 193 | 92.3% | 0.9719 |

² Measured in an earlier session with fifteen draft tokens, a BF16 KV cache, no vision tower and without patch `0004`, so its pool and speeds are not directly comparable with the other rows. Its GSM8K run used seven draft tokens and the FP8 KV cache like the others, text only.

- W8, W6, W4W6 and W4 carry their vision tower in 8 bits. On a 24-image check with the W4 decoder, the 8-bit tower scores 19/24 (23/24 answers identical to the BF16 tower), the BF16 tower 19/24, a 4-bit tower 18/24.
- W6 runs its MLPs on vLLM's Humming kernel, which serves the bit widths Marlin does not (we use 6); prefill with W6 was 2,555 tok/s at 8K tokens and 2,739 tok/s at 131K.

## Quality

Teacher-forced on 48 held-out sequences of 4,096 tokens: 50,755 assistant-response positions and 50,717 raw-text positions. By source, the 101,472 scored positions are 30,288 Brazilian Portuguese, 7,907 code and tool use, 27,895 reasoning and 35,382 general and multilingual. Every row is scored on the same positions against the BF16 model computed with the same arithmetic. Top-1 also drops on near ties, which is not damage: BF16 weights computed in float32 agree with BF16 arithmetic on only 99.07% of text positions. Intervals: bootstrap over blocks of 64 consecutive positions.

| Checkpoint | GiB | Top-1, assistant | Top-1, text | Top-1, PT-BR | Perplexity: assistant | text | PT-BR | code | reasoning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 weights, float32 arithmetic (noise floor) | 55.46 | 99.12% | 99.07% | 98.88% | 0.0% (ns) | 0.0% (ns) | 0.0% (ns) | 0.0% (ns) | 0.0% (ns) |
| W8 | 29.39 | 98.93% | 98.68% | 98.50% | +0.1% (ns) | 0.0% (ns) | 0.0% (ns) | 0.0% (ns) | 0.0% (ns) |
| W6 | 23.47 | 98.15% | 97.67% | 97.39% | -0.3% | +0.2% (ns) | 0.0% (ns) | -0.2% | 0.0% (ns) |
| W4W6 | 18.38 | 95.76% | 94.10% | 93.80% | 0.0% (ns) | +1.1% | +0.7% | +0.3% (ns) | 0.0% (ns) |
| W4 | 16.99 | 95.14% | 92.67% | 92.45% | +0.6% | +2.0% | +1.5% | +0.3% (ns) | +0.2% |
| Meta NVFP4, evaluated weight-only | 16.21 | 94.19% | 92.17% | 91.59% | +5.4% | +2.2% | +3.8% | +1.7% | +1.4% |
| Meta INT4, vendor formula, 16-bit activations | 14.92 | 93.76% | 90.13% | 89.74% | -2.6% | +2.6% | +2.0% | -0.3% (ns) | +1.4% |
| Meta INT4, vendor formula, INT8 activations (as trained; what the plugin runs) | 14.92 | 93.07% | 89.00% | 88.76% | -2.5% | +3.3% | +2.1% | -0.4% (ns) | +1.6% |
| INT4-vLLM (served layout, 16-bit activations) | 15.51 | 93.79% | 90.21% | 89.85% | -2.6% | +2.7% | +2.1% | -0.4% (ns) | +1.4% |
| INT4-Hybrid | 16.64 | 93.78% | 90.57% | 90.24% | -3.1% | +1.8% | +1.6% | -0.6% | +0.9% |
| INT4-Hybrid, wider (MLP 40–51) | 17.16 | 93.92% | 91.00% | 90.76% | -3.0% | +1.7% | +1.5% | -0.7% | +0.8% |

Meta's INT4 is a quantization-aware-trained model, not an approximation of BF16: it agrees with BF16 less than our post-training W4, and it has a lower perplexity than BF16 on chat responses.

**Overlap with the calibration data.** The tuned tensors (SignRound) were calibrated on other records of the same sources. 46,542 of the 196,608 evaluation positions share a 48-token window with that calibration data, almost all of them in prompts (system prompts, tool schemas), which are not scored; 53 of the 101,472 scored positions do. Without them the paired comparisons do not change (`results/quality-vs-meta-int4-clean-positions.json`).

### Recovering tensors of the INT4 from BF16

Each row replaces one family of tensors of Meta's INT4 with a version made from the BF16 weights; differences are paired against Meta's INT4 (16-bit activations).

| Replaced with a version made from BF16 | Top-1, text | Top-1, PT-BR | Perplexity: assistant | text | PT-BR | code |
|---|---:|---:|---:|---:|---:|---:|
| Output head → 8 bits | +0.23 pt | +0.33 pt | -0.2 pt | -0.3 pt | -0.4 pt | -0.1 pt (ns) |
| Embedding → 8 bits | +0.24 pt | +0.21 pt | -0.1 pt (ns) | -0.1 pt (ns) | 0.0 pt (ns) | -0.1 pt (ns) |
| MLP 46–51 → 6 bits (SignRound) | +0.23 pt | +0.30 pt | -0.3 pt | -0.3 pt | +0.2 pt (ns) | -0.2 pt |
| MLP 40–51 → 6 bits | +0.61 pt | +0.76 pt | -0.1 pt (ns) | -0.4 pt | +0.2 pt (ns) | -0.3 pt |
| MLP 26–51 → 6 bits | +1.26 pt | +1.12 pt | +2.8 pt | -0.3 pt (ns) | +1.4 pt | +0.2 pt (ns) |
| MLP 0–11 → 6 bits (round-to-nearest) | +0.37 pt | +0.41 pt | +0.2 pt | -0.3 pt | -0.4 pt | +0.1 pt (ns) |
| Attention 0–11 → 8 bits | +0.30 pt | +0.39 pt | +0.3 pt | -0.3 pt | -0.4 pt | +0.3 pt |
| Attention 40–51 → 8 bits | +0.26 pt | +0.25 pt | +0.1 pt (ns) | +1.3 pt | +1.2 pt | +0.3 pt |
| **Hybrid**: output head 8 bits + MLP 46–51 6 bits | +0.44 pt | +0.50 pt | -0.5 pt | -0.8 pt | -0.4 pt | -0.3 pt |

The trained INT4 is close to BF16: on the same 4-bit grid, 1.4% to 2.3% of the codes differ from plain rounding of the BF16 weights, and the norms moved by 0.10% to 0.45% (layers 0, 26 and 51; `results/int4-vs-bf16-weights.json`). That is why its tensors can be swapped. Restoring many MLPs erases the lower chat perplexity training gave the INT4, and the retrained late attention layers no longer accept the BF16 ones.

## Family comparison

All checkpoints of this project, next to Meta's official models. The same table is on every model card on Hugging Face; the numbers come from the measurements in `results/`.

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
| [Muse-Glimmer-1.5-30B-INT4-assistant-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM) (drafter) | 1.67 | — | — | — | — | 1.78 tokens per step with INT4-vLLM | — |

KL: mean KL divergence from the BF16 model's next-token distribution (lower is closer to BF16). Quality columns: offline, against BF16, on the same held-out positions as above. GSM8K: 1,319 questions, one run per checkpoint.

¹ BF16 on four cards was measured in an earlier session with fifteen draft tokens, a BF16 KV cache and no vision tower: not directly comparable.
² Meta's NVFP4 targets Blackwell GPUs and does not run natively on Ampere; it was evaluated weight-only, as an RTX 3090 would run it, and was not served.
³ W8's GSM8K run used the same text weights with the BF16 vision tower.

Speeds: single-request decode with the DFlash-2 drafter, prose / code. **2× RTX 3090** (tensor parallel 2, text only): mean of three generations per type. **4× RTX 3090** (tensor parallel 2 × pipeline parallel 2, vision loaded): shorter probe with other prompts (two sampled prose generations, one sampled code generation). The two speed columns are **not comparable with each other**; compare rows within a column. `n/m`: not measured.

## Speed in detail

Two cards, settings as above, one request generator run per arm (three prose and three code generations, a concurrency sweep, cold prefill and prefix reuse).

| Checkpoint | KV pool, tokens | Prose | Code | ms per step | Tokens per step | Total tok/s at 1 / 4 / 8 / 16 requests | Cold prefill, 5.6K / 88K tokens, tok/s |
|---|---:|---:|---:|---:|---:|---|---:|
| Meta INT4 through the community plugin | 3.38M | 79 | 324 | 23.4 | 1.72 | 77 / 171 / 257 / 258 | 1,905 / 1,804 |
| INT4-vLLM | 3.23M | 95 | 333 | 21.6 | 1.78 | 81 / 206 / 252 / 269 | 1,744 / 1,638 |
| INT4 + MLP 46–51 in 6 bits | 3.14M | 88 | 261 | 22.3 | 1.74 | 79 / 197 / 250 / 275 | 1,778 / 1,652 |
| INT4-Hybrid | 3.07M | 84 | 231 | 23.0 | 1.69 | 78 / 198 / 249 / 270 | 1,780 / 1,651 |
| W4 | 3.11M | 99 | 277 | 21.8 | 1.79 | 82 / 210 / 267 / 289 | 1,854 / 1,723 |

- **Drafter.** With Meta's INT4 through the plugin, its INT4 drafter gave prose 74–122 and code 164 tok/s against 59–60 and 154 with the NVFP4 drafter; for W4 the two were close (NVFP4 drafter 87–88 / 224, INT4 drafter 80–89 / 203). Short probe, indicative only. The INT4-based checkpoints use the INT4 drafter, the others the NVFP4 one.
- **Draft length** (an 8-bit checkpoint, four cards, short probe; sampled prose / sampled code / greedy code, tok/s): 3 drafts: 67–68 / 130 / 151; 5 drafts: 69–70 / 154 / 216; 7 drafts: 66–67 / 162 / 244; 10 drafts: 61–62 / 169 / 308; 15 drafts: 56–59 / 144 / 373. Three to seven drafts are within a few percent on sampled prose, ten is best on sampled code, fifteen only on greedy code; every other number here uses seven.
- **Host-memory all-reduce** (patch `0003`): +6% on prose without a drafter (47.1 against 44.3 tok/s, 8-bit checkpoint, four cards, short probe).
- **Served against offline:** on 724 positions the vendor formula (16-bit activations) agrees with BF16 on 92.1%; served, INT4-vLLM 91.3% / 91.4% on two cards and 91.7% on four, INT4-Hybrid 92.7% / 92.1% and 92.3%. Serving adds its own arithmetic differences.

## How the conversion works

Meta's language-model tensors are `W = (q + offset) * scale`: unsigned 4-bit codes `q`, one float16 scale and one *fractional* float16 offset per group of 256 input columns. An integer zero point cannot hold that offset. A symmetric int4 kernel computes `u * scale` with signed codes `u = q − 8`, so

```
W = u * scale + corr          corr = (8 + offset) * scale     (constant inside a group)
x @ W.T = kernel(x) + group_sum(x) @ corr.T
```

The second term is a small matrix product (26 columns for a 6,656-wide input).

- The packed bytes are reused untouched: Meta's nibble order is already the compressed-tensors order.
- Each scale is repeated to two groups of 128, the largest group Marlin takes; `corr` is stored as `weight_offset_corr` (float32).
- Patch `0001` adds `group_sum(x) @ corr.T` after the kernel call, and the per-group constant after the embedding lookup.
- With float32 scales the converted layout reproduces the vendor formula to 2.8e-08 (largest error relative to the module's largest weight, over all 718 quantized modules: decoder, embedding, output head and vision tower). vLLM keeps scales in BF16: the relative error of a module's weights (norm of the difference ÷ norm of the weights) is at most 0.33% (`model.language_model.layers.51.self_attn.v_proj`), and the largest single-weight error is 0.37% of the module's largest weight (`results/conversion-check.json`); the quality tables show no effect.
- The vision tower uses the same idea with groups of 32. Query and key projections are stored as 8-bit codes because vLLM fuses them with the 8-bit value projection. The tower stays quantized in VRAM.
- Tensor parallelism splits `corr` like the scales, so the input width of each shard must be a multiple of 256: tensor parallel 1 or 2. With four cards, add pipeline parallelism.

## Reproduce

**Requirements.** vLLM `0.35.0rc1.dev909+gebf0f0c00` (commit `ebf0f0c00`) with PyTorch 2.14 and CUDA 13; `compressed-tensors` 0.20.1 and `humming-kernels` 0.1.20 (installed with that vLLM); the CUDA toolkit (`nvcc`) for the optional all-reduce. For the scripts: Python 3.12, PyTorch, `safetensors`, `numpy`, `accelerate`, `transformers` 5.26 (which has the `muse_glimmer` model) and `compressed-tensors`; `datasets` and `tokenizers` for the calibration builder.

1. **Patch vLLM.** From the directory that contains the `vllm` package, with `REPO` pointing at this repository:
   ```bash
   patch -p1 < "$REPO/vllm-patch/0001-wna16-per-group-offset.diff"                              # required
   patch -p1 < "$REPO/vllm-patch/0002-muse-glimmer-quantized-embedding-and-drafter-over-pp.diff" # required
   patch -p1 < "$REPO/vllm-patch/0003-host-memory-all-reduce-sm86.diff"                         # optional
   cp -r "$REPO/vllm-patch/sm86_hostar" vllm/distributed/device_communicators/                  #   (its two modules)
   patch -p1 < "$REPO/vllm-patch/0004-optional-port-of-vllm-pr-75696-vision.diff"                # optional
   ```
   Patches `0002` and `0003` were applied for every measurement; `0004` for all except the BF16 four-card row and the draft-length and all-reduce ablations (it only changes the vision path); `0001` matters only for the INT4-based checkpoints, all measured with it. The all-reduce is off unless `VLLM_HOST_ALLREDUCE=1`; we ran it with `HOSTAR_LL_MAX_BYTES=16384 HOSTAR_LL_BLOCKS=8 HOSTAR_LL_THREADS=128`, and it compiles a small CUDA extension on first use.
2. **Convert Meta's packages** (CPU, about a minute; needs `meta-models/Muse-Glimmer-1.5-30B-INT4` and `-INT4-assistant` downloaded to `INT4` and `INT4-assistant`):
   ```bash
   python scripts/muse_glimmer_int4.py convert --official INT4 --pool pool
   python scripts/muse_glimmer_int4.py verify --official INT4 --pool pool        # pass/fail; exit code 1 on failure
   python scripts/muse_glimmer_int4.py convert-assistant --official INT4-assistant --out int4-assistant-vllm
   ```
3. **Assemble INT4-vLLM** (only the config and tokenizer are read from the folder given to `--bf16`, so the INT4 folder works):
   ```bash
   python scripts/muse_glimmer_study.py assemble --bf16 INT4 --work . --root . --int4 INT4 \
       --recipe recipes/int4-vllm.json --pool pool --out int4-vllm
   ```
   The folder holds symbolic links into `pool`. `links.local.json` lists their local targets; leave it out of any upload.
4. **Serve** (two cards; for four add `--pipeline-parallel-size 2`):
   ```bash
   vllm serve int4-vllm --dtype bfloat16 --tensor-parallel-size 2 \
       --max-model-len 1048576 --gpu-memory-utilization 0.95 --enable-prefix-caching \
       --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
       --speculative-config '{"method":"dflash","model":"int4-assistant-vllm","num_speculative_tokens":7}' \
       --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --enable-auto-tool-choice \
       --limit-mm-per-prompt '{"image":2,"video":0}'
   ```
   This enables images, as on four cards. The two-card measurements were text only (`'{"image":0,"video":0}'`), which leaves the vision tower unloaded and the KV pool 0.23M tokens larger. For the post-training checkpoints use Meta's NVFP4 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).

**The other checkpoints** need the BF16 model (`BF16`) and tensors tuned with SignRound on a calibration set. Each tuning job processes one layer range on one GPU; ranges can run on separate cards.

```bash
mkdir -p run work pool
python scripts/build_muse_glimmer_calib.py --sources-spec data/sources-spec.json --tokenizer-dir BF16 --out-dir calib
python scripts/muse_glimmer_quant.py prep --bf16 BF16 --work run --calib calib/calib_256x2048.npy --eval calib/heldout_16x4096.npy
python scripts/muse_glimmer_quant.py worker --bf16 BF16 --work run --ar-dir work/ar --layers 0-51           # MLPs, 4 bits ("ar")
python scripts/muse_glimmer_study.py tune --bf16 BF16 --work run --root work --name aa --scope attn \
    --bits 4 --group 32 --mlp-fixed t:ar --layers 0-51                                                        # attention, 4 bits ("aa")
python scripts/muse_glimmer_study.py stream --bf16 BF16 --work run --root work --boundaries 26
python scripts/muse_glimmer_study.py tune --bf16 BF16 --work run --root work --name m6 --scope mlp \
    --bits 6 --group 128 --layers 26-51                                                                       # MLPs, 6 bits ("m6")
python scripts/muse_glimmer_study.py assemble --bf16 BF16 --work run --root work --int4 INT4 \
    --recipe recipes/int4-hybrid.json --pool pool --out int4-hybrid
```

W8, W6, W4W6 and W4 are assembled the same way with `recipes/w8.json`, `w6.json`, `w4w6.json` and `w4.json`.

**The quality tables** use a separate held-out set:

```bash
mkdir -p eval evals
python scripts/build_muse_glimmer_calib.py --sources-spec data/sources-spec.json --tokenizer-dir BF16 --out-dir evalset \
    --calib 4x2048 --heldout 48x4096 --skip-records 3000
python scripts/muse_glimmer_quant.py prep --bf16 BF16 --work eval --calib calib/calib_256x2048.npy --eval evalset/heldout_48x4096.npy
python scripts/muse_glimmer_quant.py classes --bf16 BF16 --work eval
python scripts/muse_glimmer_quant.py teacher --bf16 BF16 --work eval
python scripts/muse_glimmer_study.py eval --bf16 BF16 --work eval --root work --int4 INT4 --labels evalset/heldout_labels.json \
    --recipe recipes/int4-hybrid.json --out evals/int4_hybrid.json
python scripts/muse_glimmer_int4.py eval --format int4 --official INT4 --bf16 BF16 --work eval \
    --labels evalset/heldout_labels.json --out evals/meta_int4.json
python scripts/muse_glimmer_paired.py --evals evals --run eval --labels evalset/heldout_labels.json --ref meta_int4
```

Passing the tuning calibration file to `prep` makes it write `eval/eval_clean_mask.pt` (evaluation positions that share no 48-token window with that file); `muse_glimmer_paired.py --keep eval/eval_clean_mask.pt` repeats a comparison on those positions only.

Tests: `PYTHONPATH=src python -m unittest discover -s tests`.

## Limits

- Speeds: one server start per arm; three generations per type on two cards, two prose and one code generation on four. Differences below about 10% are not resolved.
- No writing-quality test in any language. GSM8K is English arithmetic near its ceiling.
- The vision check is 24 synthetic images with checkable answers; no photos, scanned documents or video.
- INT4-vLLM needs tensor parallel 1 or 2. Patch `0002` passes the quantization config to the embedding and was tested only with compressed-tensors and unquantized checkpoints. vLLM's batch-invariant mode was not tested with patch `0001`; there the correction is a regular matrix product.
- The request generator, the probe, the vision check and the served-logits check are local tools, not in this repository; `results/serving.json` describes how they measured.
- The host-memory all-reduce has no cross-card check around the setup of its shared buffer: if that setup fails on one card, the other waits (behaviour of the original code).
- The calibration data includes a CC-BY-NC-4.0 dataset and Wikipedia (CC-BY-SA-3.0, GFDL); see below and the model cards of the tuned checkpoints.

## Data, tools and credits

Everything here that comes from someone else:

| What | Used for | Source and licence |
|---|---|---|
| Muse Glimmer 1.5 30B (BF16), its INT4 and NVFP4 packages and their DFlash-2 drafters, and the INT4 layout documentation (`packed_quant_config.json`, `qat_quantization_spec.json`) | every checkpoint; the conversion follows that documentation | Meta, [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and the `-INT4`, `-NVFP4` and `-assistant` repositories next to it (revisions used: `results/sizes.json`); Apache-2.0 with [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) |
| vLLM | serving; patches `0001`–`0004` modify vLLM files | [vllm-project/vllm](https://github.com/vllm-project/vllm), commit `ebf0f0c00`, Apache-2.0 |
| Marlin | the 4- and 8-bit GEMM kernels | [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) (Frantar, Castro, Chen, Hoefler, Alistarh), as shipped in vLLM, Apache-2.0 |
| Humming | the 6-bit GEMM kernels | [vllm-project/humming](https://github.com/vllm-project/humming), `humming-kernels` 0.1.20, Apache-2.0 |
| compressed-tensors | the checkpoint format; its packing helpers are imported | [vllm-project/compressed-tensors](https://github.com/vllm-project/compressed-tensors) 0.20.1, Apache-2.0 |
| DFlash-2 drafters | speculative decoding | Meta's `-INT4-assistant` and `-NVFP4-assistant` checkpoints (Apache-2.0), run by vLLM's `dflash` speculative-decoding method (Apache-2.0) |
| Host-memory all-reduce | patch `0003` and `vllm-patch/sm86_hostar/` | M. Eren Yazicilar, [lulakien/qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090): `hostar.py` is `patches/hostll/hostar.py` at `72a697b` with our 6-line fix; `cear.py` is `patches/hostar_ce/cear.py` at `40e5cb2`, unchanged; the vLLM hook is adapted from `patches/hostar_ce/cuda_communicator.py` at `40e5cb2`. Apache-2.0. The author notes he ported it from his own earlier, unpublished Inkling 2 Mini deployment. |
| Vision support for Muse Glimmer 1.5 in vLLM | patch `0004` | ruanslv, [vLLM pull request #75696](https://github.com/vllm-project/vllm/pull/75696), head `9a768a060`, open when this was written; partial port; Apache-2.0 |
| Community recipe for 2× RTX 3090 | the starting point for serving the INT4 package, and the baseline in the tables (its `glimmer_q4` plugin, unmodified); none of its code is included | [tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090), commit `8c15c4d`, Apache-2.0 |
| SignRound / AutoRound | the tuning algorithm, implemented independently in `muse_glimmer_quant.py` and `muse_glimmer_study.py` | Cheng et al., "Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs", [arXiv:2309.05516](https://arxiv.org/abs/2309.05516); [intel/auto-round](https://github.com/intel/auto-round) |
| GSM8K and its harness | the task check | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (Cobbe et al., 2021), MIT; vLLM's `gsm8k_eval.py` at the commit above |

Calibration and evaluation text (pinned revisions in `data/sources-spec.json`; no text is redistributed here):

| Dataset | Slice | Licence |
|---|---|---|
| `dominguesm/Canarim-Instruct-PTBR-Dataset` | ptbr | cc-by-nc-4.0 |
| `wikimedia/wikipedia` (20231101.pt) | ptbr | cc-by-sa-3.0 AND gfdl |
| `HuggingFaceFW/fineweb-2` (por_Latn) | ptbr | odc-by |
| `nvidia/Nemotron-Agentic-v1` | code tools | cc-by-4.0 |
| `nvidia/OpenCodeInstruct` | code tools | cc-by-4.0 |
| `nvidia/OpenMathReasoning` | reasoning think | cc-by-4.0 |
| `nvidia/Nemotron-Science-v1` | reasoning think | cc-by-4.0 |
| `allenai/tulu-3-sft-mixture` | general multilingual | odc-by |
| `HuggingFaceFW/fineweb-edu` (sample-10BT) | general multilingual | odc-by |
| `wikimedia/wikipedia` (20231101.zh) | general multilingual | cc-by-sa-3.0 AND gfdl |

`allenai/tulu-3-sft-mixture` is a mixture whose parts keep their own terms; see its dataset card.

Original to this repository: the per-group-offset conversion and patch `0001`, patch `0002`, the scripts, tests, recipes, measurements and documentation.

## Licence

Scripts, tests, `src/`, `data/`, recipes, results and documentation: MIT (`LICENSE`). Everything under `vllm-patch/`: Apache-2.0 (`vllm-patch/LICENSE`), as modifications of Apache-2.0 code; see `NOTICE`. No model weights are in this repository; checkpoints built with it keep Meta's licence and usage policy.
