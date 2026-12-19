#!/usr/bin/env python3
"""Hybrid W8/W4 quantization of a dense Muse Glimmer text decoder.

Layers are streamed one at a time from the BF16 safetensors shards. Calibration is
teacher-forced (every layer is tuned against the full-precision input and output of
that layer), so the per-layer results can be composed into any W8/W4 allocation later.

Subcommands:
  prep      token arrays -> embedded layer-0 inputs (calibration and evaluation)
  verify    manual layer chain against the transformers text model (first N layers)
  teacher   full-precision pass: calibration boundaries + final hidden state of the eval set
  worker    SignRound (AutoRound) of the MLP projections of a layer range, W4 symmetric
  scan      end-to-end sensitivity: one perturbed layer at a time, KL at the logits
  classes   which positions predict assistant text, raw text or untrained prompt tokens
  plan      candidate recipes ranked by the measured sensitivity
  eval      end-to-end fidelity of a recipe against the full-precision teacher
  pool      shared files of every recipe: unquantized tensors and W8 per-channel projections
  assemble  compose a compressed-tensors (pack-quantized) checkpoint for a recipe out of links

Sizes, layer counts and group sizes come from the checkpoint config or the CLI.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ctpack as ctp  # noqa: E402

MLP = ("gate_proj", "up_proj", "down_proj")
ATT = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")
LAYER_PREFIX = "model.language_model.layers."
BF16 = torch.bfloat16


def log(*parts: Any) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def write_json(path: Path, payload: Any) -> None:
    # one temporary name per process: parallel workers write the same meta.json at start-up
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Quantization math (shared by tuning, evaluation and packing)
# ---------------------------------------------------------------------------


def rtn_codes(weight: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric round-to-nearest codes and BF16 scales, same convention as the packer."""
    return ctp.quantize_symmetric_wna16(weight, bits, group_size, scale_dtype=BF16)


def dequant(codes: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = BF16) -> torch.Tensor:
    out_f, in_f = codes.shape
    groups = scale.shape[1]
    w = codes.to(torch.float32).view(out_f, groups, in_f // groups) * scale.to(torch.float32).unsqueeze(-1)
    return w.view(out_f, in_f).to(dtype)


def signround_scale(w_neg: torch.Tensor, w_pos: torch.Tensor, ms: torch.Tensor, xs: torch.Tensor, qmax: int):
    return torch.maximum(w_neg * ms, w_pos * xs).clamp_min(0.0) / float(qmax)


class SignRoundParam:
    """Trainable rounding offsets and range scales of one 2D weight (W-bit symmetric, grouped)."""

    def __init__(self, weight: torch.Tensor, bits: int, group_size: int):
        out_f, in_f = weight.shape
        self.shape = (out_f, in_f)
        self.bits = bits
        self.group_size = group_size
        self.qmin, self.qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        self.w = weight.detach().to(torch.float32).view(out_f, in_f // group_size, group_size)
        self.w_neg = (-self.w).clamp_min(0.0).amax(dim=-1)
        self.w_pos = self.w.clamp_min(0.0).amax(dim=-1)
        self.v = torch.zeros_like(self.w, requires_grad=True)
        self.ms = torch.ones_like(self.w_neg, requires_grad=True)
        self.xs = torch.ones_like(self.w_pos, requires_grad=True)

    def params(self) -> list[torch.Tensor]:
        return [self.v, self.ms, self.xs]

    def fake_quant(self) -> torch.Tensor:
        raw = signround_scale(self.w_neg, self.w_pos, self.ms, self.xs, self.qmax)
        scale = (raw.to(BF16).to(torch.float32) - raw).detach() + raw
        nonzero = scale > 0
        safe = torch.where(nonzero, scale, torch.ones_like(scale)).unsqueeze(-1)
        x = self.w / safe + self.v
        q = ((x.round() - x).detach() + x).clamp(self.qmin, self.qmax)
        q = torch.where(nonzero.unsqueeze(-1), q, torch.zeros_like(q))
        return (q * scale.unsqueeze(-1)).view(self.shape)

    @torch.no_grad()
    def codes(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = signround_scale(self.w_neg, self.w_pos, self.ms, self.xs, self.qmax).to(BF16)
        s32 = scale.to(torch.float32)
        nonzero = s32 > 0
        safe = torch.where(nonzero, s32, torch.ones_like(s32)).unsqueeze(-1)
        q = torch.round(self.w / safe + self.v)
        q = torch.where(nonzero.unsqueeze(-1), q, torch.zeros_like(q))
        return q.clamp(self.qmin, self.qmax).to(torch.int8).view(self.shape), scale

    @torch.no_grad()
    def step(self, lr: float) -> None:
        self.v.add_(self.v.grad.sign(), alpha=-lr).clamp_(-0.5, 0.5)
        self.ms.add_(self.ms.grad.sign(), alpha=-lr).clamp_(0.0, 1.0)
        self.xs.add_(self.xs.grad.sign(), alpha=-lr).clamp_(0.0, 1.0)
        self.v.grad = self.ms.grad = self.xs.grad = None


def pack_codes(codes: torch.Tensor, scale: torch.Tensor, bits: int) -> dict[str, torch.Tensor]:
    packed = ctp.pack_wna16_int32(codes, bits, packed_dim=1)
    back = ctp.unpack_wna16_symmetric(packed, num_bits=bits, weight_shape=list(codes.shape))
    if not torch.equal(back.to(torch.int8), codes):
        raise RuntimeError("pack/unpack round trip changed the codes")
    return {
        "weight_packed": packed.cpu(),
        "weight_scale": scale.to(BF16).cpu(),
        "weight_shape": torch.tensor(list(codes.shape), dtype=torch.int64),
    }


def unpack_dequant(tensors: dict[str, torch.Tensor], prefix: str, bits: int, device) -> torch.Tensor:
    packed = tensors[prefix + "weight_packed"].to(device)
    scale = tensors[prefix + "weight_scale"].to(device)
    shape = [int(x) for x in tensors[prefix + "weight_shape"]]
    codes = ctp.unpack_wna16_symmetric(packed, num_bits=bits, weight_shape=shape)
    return dequant(codes, scale)


# ---------------------------------------------------------------------------
# Streaming source checkpoint
# ---------------------------------------------------------------------------


class Source:
    def __init__(self, bf16_dir: Path):
        from transformers import AutoConfig

        self.dir = Path(bf16_dir)
        self.weight_map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.config = AutoConfig.from_pretrained(self.dir)
        self.tc = self.config.text_config
        self.tc._attn_implementation = "sdpa"
        self.num_layers = int(self.tc.num_hidden_layers)

    def tensors(self, prefix: str, device: str = "cpu", exact: bool = False) -> dict[str, torch.Tensor]:
        by_file: dict[str, list[str]] = {}
        for key, fname in self.weight_map.items():
            if (key == prefix) if exact else key.startswith(prefix):
                by_file.setdefault(fname, []).append(key)
        out: dict[str, torch.Tensor] = {}
        for fname, keys in by_file.items():
            with safe_open(str(self.dir / fname), framework="pt", device=device) as handle:
                for key in keys:
                    out[key if exact else key[len(prefix):]] = handle.get_tensor(key)
        if not out:
            raise KeyError(f"no tensor matches {prefix!r}")
        return out

    def layer_ready(self, index: int) -> bool:
        files = {f for k, f in self.weight_map.items() if k.startswith(f"{LAYER_PREFIX}{index}.")}
        return all((self.dir / f).exists() for f in files)

    def layer(self, index: int, device: str):
        from accelerate import init_empty_weights
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

        with init_empty_weights():
            module = MuseGlimmerTextDecoderLayer(self.tc, index)
        module.load_state_dict(self.tensors(f"{LAYER_PREFIX}{index}.", device=device), assign=True, strict=True)
        module.eval().requires_grad_(False)
        return module

    def head(self, device: str) -> "Head":
        norm_w = self.tensors("model.language_model.norm.weight", device=device, exact=True)
        lm_w = self.tensors("lm_head.weight", device=device, exact=True)
        return Head(self.tc, norm_w["model.language_model.norm.weight"], lm_w["lm_head.weight"])


class Head:
    """Final norm + lm_head + output multiplier + tanh soft cap, as in the model forward."""

    def __init__(self, tc, norm_weight: torch.Tensor, lm_weight: torch.Tensor):
        self.eps = float(tc.rms_norm_eps)
        self.norm_weight = norm_weight
        self.lm_weight = lm_weight
        self.mult = float(tc.output_multiplier)
        self.cap = tc.final_logit_softcapping

    @torch.no_grad()
    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        x = hidden.float()
        x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return (x * self.norm_weight.float()).type_as(hidden)

    @torch.no_grad()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        out = F.linear(self.final_norm(hidden), self.lm_weight).float() * self.mult
        if self.cap is not None:
            out = torch.tanh(out / float(self.cap)) * float(self.cap)
        return out


class Context:
    """Per-sequence-length masks and rotary embeddings, built with the model's own helpers."""

    def __init__(self, source: Source, device: str):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextRotaryEmbedding

        self.source = source
        self.device = device
        self.rotary = MuseGlimmerTextRotaryEmbedding(source.tc).to(device)
        self.cache: dict[int, tuple] = {}

    def get(self, x: torch.Tensor):
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        length = (int(x.shape[1]), x.dtype)
        if length not in self.cache:
            pos = torch.arange(length[0], device=x.device).unsqueeze(0)
            kwargs = {
                "config": self.source.tc,
                "inputs_embeds": x[:1],
                "attention_mask": None,
                "cache": None,
                "position_ids": pos,
            }
            masks = {
                "full_attention": create_causal_mask(**kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**kwargs),
            }
            self.cache[length] = (masks, self.rotary(x[:1], pos), pos)
        return self.cache[length]


def attn_part(layer, x: torch.Tensor, ctx: Context, index: int) -> torch.Tensor:
    masks, pos_emb, pos = ctx.get(x)
    tc = ctx.source.tc
    y = layer.input_layernorm(x)
    y, _ = layer.self_attn(
        hidden_states=y,
        position_embeddings=pos_emb if tc.layer_rope_theta[index] else None,
        attention_mask=masks[tc.layer_types[index]],
        position_ids=pos,
        cache=None,
    )
    return x + layer.post_attention_layernorm(y)


def mlp_part(layer, h: torch.Tensor) -> torch.Tensor:
    return h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))


@torch.no_grad()
def run_layer(layer, x_all: torch.Tensor, ctx: Context, index: int, batch: int, part: str = "full") -> torch.Tensor:
    """Run a layer over [S, T, D] kept on CPU (or wherever it lives); returns a tensor on the same device."""
    out = torch.empty_like(x_all)
    compute_dtype = layer.mlp.gate_proj.weight.dtype
    for start in range(0, x_all.shape[0], batch):
        x = x_all[start : start + batch].to(ctx.device, dtype=compute_dtype)
        h = attn_part(layer, x, ctx, index)
        y = h if part == "attn" else mlp_part(layer, h)
        out[start : start + batch] = y.to(device=x_all.device, dtype=x_all.dtype)
    return out


def apply_scheme(layer, index: int, attn: str, mlp: str, ar_dir: Path | None, group_size: int) -> None:
    """Replace layer weights in place. Schemes: fp, w8, w4rtn, w4ar (mlp only), fp32 (whole layer).

    fp32 keeps the full-precision weights and only runs the layer in float32: it measures how much the
    logits move under a change of arithmetic alone (the numerical-noise reference of the harness).
    """
    device = layer.mlp.gate_proj.weight.device
    if "fp32" in (attn, mlp):
        layer.float()
        return
    def rtn(weight: torch.Tensor, scheme: str) -> torch.Tensor:
        bits, gs = {"w8": (8, -1), "w8g": (8, group_size), "w4rtn": (4, group_size)}[scheme]
        return dequant(*rtn_codes(weight, bits, gs))

    if attn != "fp":
        for name in ATT:
            lin = getattr(layer.self_attn, name)
            lin.weight = torch.nn.Parameter(rtn(lin.weight.data, attn), requires_grad=False)
    # mlp schemes that take tuned W4 codes for some projections: w4ar (all three),
    # gu4d8 (gate/up tuned W4, down W8), gu8d4 (gate/up W8, down tuned W4)
    tuned = {"w4ar": MLP, "gu4d8": ("gate_proj", "up_proj"), "gu8d4": ("down_proj",)}
    if mlp in tuned:
        if ar_dir is None:
            raise ValueError(f"{mlp} needs --ar-dir")
        tensors = {}
        ar_file = ar_dir / f"L{index:02d}.safetensors"
        while not ar_file.exists():
            time.sleep(5)
        with safe_open(str(ar_file), framework="pt", device=str(device)) as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
        for name in MLP:
            lin = getattr(layer.mlp, name)
            if name in tuned[mlp]:
                w = unpack_dequant(tensors, f"{LAYER_PREFIX}{index}.mlp.{name}.", 4, device)
            else:
                w = rtn(lin.weight.data, "w8")
            lin.weight = torch.nn.Parameter(w, requires_grad=False)
    elif mlp != "fp":
        for name in MLP:
            lin = getattr(layer.mlp, name)
            lin.weight = torch.nn.Parameter(rtn(lin.weight.data, mlp), requires_grad=False)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def fidelity(h_student: torch.Tensor, h_teacher: torch.Tensor, tokens: torch.Tensor, head: Head, device: str,
             chunk: int = 1024, head_teacher: Head | None = None) -> dict[str, torch.Tensor]:
    """Per-token KL(teacher || student), top-1 agreement and NLL of both, for [S, T, D] hidden states."""
    kls, agree, nll_s, nll_t = [], [], [], []
    for s in range(h_student.shape[0]):
        for start in range(0, h_student.shape[1], chunk):
            lps = torch.log_softmax(head.logits(h_student[s, start : start + chunk].to(device)), dim=-1)
            lpt = torch.log_softmax((head_teacher or head).logits(h_teacher[s, start : start + chunk].to(device)), dim=-1)
            kls.append((lpt.exp() * (lpt - lps)).sum(-1).cpu())
            agree.append((lps.argmax(-1) == lpt.argmax(-1)).cpu())
            labels = tokens[s, start + 1 : start + chunk + 1].to(device)
            n = labels.numel()
            if n:
                nll_s.append(-lps[:n].gather(-1, labels[:, None]).squeeze(-1).cpu())
                nll_t.append(-lpt[:n].gather(-1, labels[:, None]).squeeze(-1).cpu())
            del lps, lpt
    return {"kl": torch.cat(kls), "agree": torch.cat(agree), "nll_s": torch.cat(nll_s), "nll_t": torch.cat(nll_t)}


CLASS_NAMES = {1: "assistant", 2: "text", 0: "prompt"}


def position_classes(tokens: np.ndarray, tokenizer) -> torch.Tensor:
    """Class of the token each position predicts: 1 assistant message, 2 raw-text document, 0 anything else.

    System and user turns, chat headers and whatever precedes the first document start of a row are class 0:
    a chat model is not trained to predict them, so its output there is not a fidelity target.
    """
    bos = tokenizer.bos_token_id
    start, message, eot = (tokenizer.convert_tokens_to_ids(t) for t in ("<|start|>", "<|message|>", "<|eot|>"))
    target = np.zeros(tokens.shape, dtype=np.int8)
    for r, row in enumerate(tokens):
        n = len(row)
        mode = "unknown"
        i = 0
        while i < n:
            t = int(row[i])
            if t == bos:
                mode = "chat" if i + 1 < n and int(row[i + 1]) == start else "text"
                i += 1
            elif mode == "text":
                target[r, i] = 2
                i += 1
            elif mode == "chat" and t == start:
                j = i + 1
                while j < n and int(row[j]) != message:
                    j += 1
                role = tokenizer.decode(row[i + 1 : j].tolist()).strip()
                k = j + 1
                while k < n and int(row[k]) != eot:
                    k += 1
                if role.startswith("assistant"):
                    target[r, j + 1 : min(k + 1, n)] = 1
                i = k + 1
            else:
                i += 1
    classes = np.zeros(tokens.shape, dtype=np.int8)
    classes[:, :-1] = target[:, 1:]
    return torch.from_numpy(classes)


def by_class(m: dict[str, torch.Tensor], classes: torch.Tensor) -> dict[str, Any]:
    out = {name: summarize(subset(m, classes == value)) for value, name in CLASS_NAMES.items()
           if bool((classes == value).any())}
    out["target"] = summarize(subset(m, classes > 0))
    return out


def cmd_classes(args) -> None:
    from transformers import AutoTokenizer

    tokens = torch.load(args.work / "eval_tokens.pt").numpy()
    classes = position_classes(tokens, AutoTokenizer.from_pretrained(args.bf16))
    torch.save(classes, args.work / "eval_classes.pt")
    counts = {name: int((classes == value).sum()) for value, name in CLASS_NAMES.items()}
    write_json(args.work / "eval_classes.json", {"counts": counts, "per_row": [
        {name: int((row == value).sum()) for value, name in CLASS_NAMES.items()} for row in classes]})
    log("classes", counts)


def subset(m: dict[str, torch.Tensor], token_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Select tokens by a [S, T] boolean mask (labels exist for every position but the last of each row)."""
    flat = token_mask.reshape(-1)
    lab = token_mask[:, :-1].reshape(-1)
    return {"kl": m["kl"][flat], "agree": m["agree"][flat], "nll_s": m["nll_s"][lab], "nll_t": m["nll_t"][lab]}


def summarize(m: dict[str, torch.Tensor]) -> dict[str, float]:
    kl = m["kl"].double().clamp_min(0)
    return {
        "tokens": int(kl.numel()),
        "kl_mean": float(kl.mean()),
        "kl_median": float(kl.median()),
        "kl_p99": float(kl.quantile(0.99)),
        "kl_p999": float(kl.quantile(0.999)),
        "top1_agree": float(m["agree"].double().mean()),
        "nll_teacher": float(m["nll_t"].double().mean()),
        "nll_student": float(m["nll_s"].double().mean()),
        "delta_nll": float(m["nll_s"].double().mean() - m["nll_t"].double().mean()),
    }


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_prep(args) -> None:
    source = Source(args.bf16)
    emb = source.tensors("model.language_model.embed_tokens.weight", exact=True)["model.language_model.embed_tokens.weight"]
    eps = float(source.tc.rms_norm_eps)
    for name, path in (("calib", args.calib), ("eval", args.eval)):
        tokens = torch.from_numpy(np.load(path).astype(np.int64))
        if tokens.max() >= emb.shape[0] or tokens.min() < 0:
            raise ValueError(f"{path}: token id outside the vocabulary")
        out = torch.empty((*tokens.shape, emb.shape[1]), dtype=BF16)
        for start in range(0, tokens.shape[0], 16):
            x = F.embedding(tokens[start : start + 16], emb).float()
            x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)
            out[start : start + 16] = x.to(BF16)
        torch.save(out, args.out / f"{name}_x00.pt")
        torch.save(tokens, args.out / f"{name}_tokens.pt")
        log(name, tuple(out.shape), "saved")
    calib = np.load(args.calib).astype(np.int32)
    held = np.load(args.eval).astype(np.int32)
    window = args.window
    seen = set()
    for row in calib:
        data = row.tobytes()
        for i in range(0, (len(row) - window) * 4 + 1, 4):
            seen.add(hash(data[i : i + window * 4]))
    mask = torch.ones(held.shape, dtype=torch.bool)
    for r, row in enumerate(held):
        data = row.tobytes()
        for i in range(len(row) - window + 1):
            if hash(data[i * 4 : (i + window) * 4]) in seen:
                mask[r, i : i + window] = False
    torch.save(mask, args.out / "eval_clean_mask.pt")
    log("clean eval tokens", int(mask.sum()), "of", mask.numel())


def cmd_verify(args) -> None:
    """Chain layers by hand and compare with the transformers text model on the first N layers."""
    from accelerate import init_empty_weights
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

    source = Source(args.bf16)
    device = "cuda:0"
    n = args.layers
    tokens = torch.load(args.work / "eval_tokens.pt")[:2].to(device)
    tc = copy.deepcopy(source.tc)
    tc.num_hidden_layers = n
    tc.layer_types = list(source.tc.layer_types[:n])
    tc.layer_rope_theta = list(source.tc.layer_rope_theta[:n])
    tc._attn_implementation = "sdpa"
    with init_empty_weights():
        model = MuseGlimmerTextModel(tc)
    state = {}
    for name in ("embed_tokens.weight", "norm.weight"):
        key = "model.language_model." + name
        state[name] = source.tensors(key, device=device, exact=True)[key]
    for i in range(n):
        for key, value in source.tensors(f"{LAYER_PREFIX}{i}.", device=device).items():
            state[f"layers.{i}.{key}"] = value
    missing = model.load_state_dict(state, assign=True, strict=False)
    log("load:", "missing", list(missing.missing_keys), "unexpected", list(missing.unexpected_keys))
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=tokens, use_cache=False).last_hidden_state
        ctx = Context(source, device)
        x = torch.load(args.work / "eval_x00.pt")[:2].to(device)
        emb_ref = model.embed_tokens(tokens)
        log("embed max abs diff", float((emb_ref.float() - x.float()).abs().max()))
        for i in range(n):
            layer = model.layers[i]
            direct = layer(
                x,
                position_embeddings=ctx.get(x)[1] if source.tc.layer_rope_theta[i] else None,
                attention_mask=ctx.get(x)[0][source.tc.layer_types[i]],
                position_ids=ctx.get(x)[2],
                cache=None,
            )
            mine = mlp_part(layer, attn_part(layer, x, ctx, i))
            log(f"layer {i} ({source.tc.layer_types[i]}): two-part vs forward max abs diff",
                float((direct.float() - mine.float()).abs().max()))
            x = mine
        head = Head(source.tc, model.norm.weight, model.norm.weight)
        mine_final = head.final_norm(x)
    diff = (ref.float() - mine_final.float()).abs()
    rel = float(diff.pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt())
    log("chain vs model: max abs", float(diff.max()), "relative rms", rel)
    write_json(args.work / "verify.json", {"layers": n, "max_abs": float(diff.max()), "relative_rms": rel})
    if rel > args.tolerance:
        raise SystemExit(f"manual chain diverges from the model (relative rms {rel})")


def cmd_teacher(args) -> None:
    source = Source(args.bf16)
    device = "cuda:0"
    ctx = Context(source, device)
    calib = torch.load(args.work / "calib_x00.pt")
    evalx = torch.load(args.work / "eval_x00.pt")
    boundaries = sorted(int(b) for b in args.boundaries.split(",") if b)
    last = max(boundaries) if boundaries else 0
    for i in range(source.num_layers):
        while not source.layer_ready(i):
            time.sleep(10)
        if i in boundaries:
            tmp = args.work / f"calib_x{i:02d}.pt.tmp"
            torch.save(calib, tmp)
            tmp.replace(args.work / f"calib_x{i:02d}.pt")
            log("boundary", i, "saved")
        t0 = time.time()
        layer = source.layer(i, device)
        if i < last:
            calib = run_layer(layer, calib, ctx, i, args.batch)
        evalx = run_layer(layer, evalx, ctx, i, 2)
        log(f"layer {i:02d} {time.time() - t0:.1f}s eval rms {float(evalx.float().pow(2).mean().sqrt()):.4f}")
        del layer
    torch.save(evalx, args.work / "eval_teacher_final.pt")
    head = source.head(device)
    tokens = torch.load(args.work / "eval_tokens.pt")
    m = fidelity(evalx, evalx, tokens, head, device)
    stats = summarize(m)
    stats["perplexity"] = float(np.exp(stats["nll_teacher"]))
    write_json(args.work / "teacher.json", stats)
    log("teacher", stats)


def tune_mlp(layer, h_all: torch.Tensor, y_all: torch.Tensor, device: str, *, iters: int, seqs_per_batch: int,
             val_seqs: int, group_size: int, seed: int, checks: int = 8) -> tuple[dict[str, tuple], dict[str, Any]]:
    """SignRound on the three MLP projections against the layer's full-precision output."""
    gen = torch.Generator().manual_seed(seed)
    n_train = h_all.shape[0] - val_seqs
    pre, post, act = layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm, layer.mlp.act_fn
    weights = {name: getattr(layer.mlp, name).weight.data for name in MLP}

    def branch(h: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.autocast("cuda", dtype=BF16):
            n = pre(h)
            return post(F.linear(act(F.linear(n, w["gate_proj"])) * F.linear(n, w["up_proj"]), w["down_proj"]))

    h_val = h_all[n_train:].to(device)
    tgt_val = y_all[n_train:].to(device).float() - h_val.float()
    denom = float(tgt_val.pow(2).mean())

    @torch.no_grad()
    def val_error(w: dict[str, torch.Tensor]) -> float:
        total = 0.0
        for s in range(h_val.shape[0]):
            total += float((branch(h_val[s : s + 1], w).float() - tgt_val[s : s + 1]).pow(2).mean())
        return total / h_val.shape[0] / denom

    metrics: dict[str, Any] = {"val_denominator": denom}
    metrics["val_rel_w8"] = val_error({n: dequant(*rtn_codes(w, 8, -1)) for n, w in weights.items()})
    metrics["val_rel_w4rtn"] = val_error({n: dequant(*rtn_codes(w, 4, group_size)) for n, w in weights.items()})

    best = {name: rtn_codes(w, 4, group_size) for name, w in weights.items()}
    best_err, best_iter = metrics["val_rel_w4rtn"], 0
    params = {name: SignRoundParam(w, 4, group_size) for name, w in weights.items()}
    t0 = time.time()
    trace = []
    check_every = max(1, iters // checks)
    order = torch.randperm(n_train, generator=gen)
    cursor = 0
    for it in range(iters):
        if cursor + seqs_per_batch > n_train:
            order = torch.randperm(n_train, generator=gen)
            cursor = 0
        idx = order[cursor : cursor + seqs_per_batch]
        cursor += seqs_per_batch
        h = h_all[idx].to(device)
        tgt = y_all[idx].to(device).float() - h.float()
        out = branch(h, {name: p.fake_quant() for name, p in params.items()})
        loss = F.mse_loss(out.float(), tgt)
        loss.backward()
        lr = (1.0 / iters) * (1.0 - it / iters)
        for p in params.values():
            p.step(lr)
        train_loss = float(loss) / denom
        del h, tgt, out, loss
        if (it + 1) % check_every == 0 or it == iters - 1:
            cand = {name: p.codes() for name, p in params.items()}
            err = val_error({n: dequant(*cand[n]) for n in MLP})
            trace.append([it + 1, train_loss, err])
            if err < best_err:
                best, best_err, best_iter = cand, err, it + 1
            del cand
    metrics["train_seconds"] = time.time() - t0
    metrics["train_trace"] = trace
    metrics["val_rel_w4ar"] = best_err
    metrics["best_iter"] = best_iter
    del params
    torch.cuda.empty_cache()
    result = best
    return result, metrics


def cmd_worker(args) -> None:
    source = Source(args.bf16)
    device = "cuda:0"
    ctx = Context(source, device)
    first, last = (int(x) for x in args.layers.split("-"))
    start_file = args.work / f"calib_x{first:02d}.pt"
    while not start_file.exists():
        time.sleep(5)
    time.sleep(args.settle)
    x = torch.load(start_file)
    args.ar_dir.mkdir(parents=True, exist_ok=True)
    for i in range(first, last + 1):
        done = args.ar_dir / f"L{i:02d}.json"
        while not source.layer_ready(i):
            time.sleep(10)
        t0 = time.time()
        layer = source.layer(i, device)
        h_fp = run_layer(layer, x, ctx, i, args.batch, part="attn")
        y = torch.empty_like(h_fp)
        with torch.no_grad():
            for s in range(0, h_fp.shape[0], args.batch):
                y[s : s + args.batch] = mlp_part(layer, h_fp[s : s + args.batch].to(device)).cpu()
        del h_fp
        if done.exists() and not args.redo:
            log(f"layer {i:02d} already done, teacher only")
            x = y
            del layer
            continue
        originals = {name: getattr(layer.self_attn, name).weight for name in ATT}
        apply_scheme(layer, i, "w8", "fp", None, args.group_size)
        h_q = run_layer(layer, x, ctx, i, args.batch, part="attn")
        for name, param in originals.items():
            getattr(layer.self_attn, name).weight = param
        t1 = time.time()
        result, metrics = tune_mlp(layer, h_q, y, device, iters=args.iters, seqs_per_batch=args.seqs_per_batch,
                                   val_seqs=args.val_seqs, group_size=args.group_size, seed=args.seed + i)
        tensors = {}
        for name in MLP:
            for key, value in pack_codes(result[name][0], result[name][1], 4).items():
                tensors[f"{LAYER_PREFIX}{i}.mlp.{name}.{key}"] = value
        tmp = args.ar_dir / f"L{i:02d}.safetensors.tmp"
        save_file(tensors, str(tmp))
        tmp.replace(args.ar_dir / f"L{i:02d}.safetensors")
        metrics.update({"layer": i, "layer_type": source.tc.layer_types[i], "teacher_seconds": t1 - t0,
                        "total_seconds": time.time() - t0, "iters": args.iters, "group_size": args.group_size,
                        "calib_shape": list(x.shape), "seed": args.seed + i})
        write_json(done, metrics)
        log(f"layer {i:02d} w8 {metrics['val_rel_w8']:.2e} rtn {metrics['val_rel_w4rtn']:.3e} "
            f"ar {metrics['val_rel_w4ar']:.3e} train {metrics['train_seconds']:.0f}s total {metrics['total_seconds']:.0f}s")
        x = y
        del layer, h_q, y, result, tensors
        torch.cuda.empty_cache()


VARIANTS = {
    "mlp_w4ar": ("fp", "w4ar"),
    "mlp_w4rtn": ("fp", "w4rtn"),
    "attn_w4rtn": ("w4rtn", "fp"),
    "all_w8": ("w8", "w8"),
    "mlp_w8": ("fp", "w8"),
    "attn_w8": ("w8", "fp"),
}


def cmd_scan(args) -> None:
    """Leave-one-in sensitivity: layer L perturbed, every other layer full precision, KL at the logits."""
    source = Source(args.bf16)
    device = "cuda:0"
    ctx = Context(source, device)
    attn, mlp = VARIANTS[args.variant]
    eval_rows = [int(r) for r in args.rows.split(",")]
    tokens = torch.load(args.work / "eval_tokens.pt")[eval_rows]
    clean = torch.load(args.work / "eval_clean_mask.pt")[eval_rows]
    classes = torch.load(args.work / "eval_classes.pt")[eval_rows]
    dump_kl: list[torch.Tensor] = []
    dump_agree: list[torch.Tensor] = []
    teacher = torch.load(args.work / "eval_x00.pt")[eval_rows].to(device)
    streams: list[torch.Tensor] = []
    for i in range(source.num_layers):
        t0 = time.time()
        layer = source.layer(i, device)
        keep = {name: getattr(layer.self_attn, name).weight for name in ATT}
        keep.update({"mlp." + name: getattr(layer.mlp, name).weight for name in MLP})
        apply_scheme(layer, i, attn, mlp, args.ar_dir, args.group_size)
        fresh = run_layer(layer, teacher, ctx, i, 1)
        for name in ATT:
            getattr(layer.self_attn, name).weight = keep[name]
        for name in MLP:
            getattr(layer.mlp, name).weight = keep["mlp." + name]
        for j in range(len(streams)):
            streams[j] = run_layer(layer, streams[j], ctx, i, 1)
        teacher = run_layer(layer, teacher, ctx, i, 1)
        streams.append(fresh)
        del layer
        log(f"scan {args.variant} layer {i:02d} {time.time() - t0:.1f}s")
    head = source.head(device)
    rows = []
    for i, stream in enumerate(streams):
        m = fidelity(stream, teacher, tokens, head, device)
        stats = summarize(m)
        stats["clean"] = summarize(subset(m, clean))
        stats.update(by_class(m, classes))
        dump_kl.append(m["kl"].float())
        dump_agree.append(m["agree"])
        stats.update({"layer": i, "layer_type": source.tc.layer_types[i]})
        rows.append(stats)
    torch.save({"kl": torch.stack(dump_kl), "agree": torch.stack(dump_agree), "rows": eval_rows},
               args.out.with_suffix(".pt"))
    write_json(args.out, {"variant": args.variant, "tokens": int(tokens.numel()), "eval_rows": eval_rows,
                          "rows": rows})
    log("scan done", args.variant)


E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def nvfp4_dequant(packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor, group: int = 16,
                  dtype: torch.dtype = BF16) -> torch.Tensor:
    """ModelOpt NVFP4 weight -> float: E2M1 nibbles (low first) x E4M3 block scale x tensor scale."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"expected packed uint8 codes, got {packed.dtype}")
    rows, half = packed.shape
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    scale = block_scale.view(torch.float8_e4m3fn).to(torch.float32) * global_scale.to(torch.float32)
    out = torch.empty((rows, half * 2), dtype=dtype, device=packed.device)
    step = max(1, (1 << 26) // (half * 2))
    for a in range(0, rows, step):
        chunk = packed[a : a + step]
        nib = torch.stack((chunk & 0x0F, chunk >> 4), dim=-1).reshape(chunk.shape[0], half * 2)
        val = table[(nib & 0x07).long()] * torch.where((nib & 0x08) > 0, -1.0, 1.0)
        val = val.view(chunk.shape[0], -1, group) * scale[a : a + step].unsqueeze(-1)
        out[a : a + step] = val.view(chunk.shape[0], half * 2).to(dtype)
    return out


class OfficialNvfp4(Source):
    """A ModelOpt NVFP4 checkpoint read as weight-only (W4A16): every quantized linear is dequantized."""

    def linear(self, raw: dict[str, torch.Tensor], name: str) -> torch.Tensor:
        return nvfp4_dequant(raw[name + ".weight"], raw[name + ".weight_scale"], raw[name + ".weight_scale_2"])

    def layer(self, index: int, device: str):
        from accelerate import init_empty_weights
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

        raw = self.tensors(f"{LAYER_PREFIX}{index}.", device=device)
        state = {k: v for k, v in raw.items() if "layernorm" in k}
        for name in ATT:
            state[f"self_attn.{name}.weight"] = self.linear(raw, f"self_attn.{name}")
        for name in MLP:
            state[f"mlp.{name}.weight"] = self.linear(raw, f"mlp.{name}")
        with init_empty_weights():
            module = MuseGlimmerTextDecoderLayer(self.tc, index)
        module.load_state_dict(state, assign=True, strict=True)
        module.eval().requires_grad_(False)
        return module

    def head(self, device: str) -> "Head":
        norm = self.tensors("model.language_model.norm.weight", device=device, exact=True)
        raw = self.tensors("lm_head.", device=device)
        return Head(self.tc, norm["model.language_model.norm.weight"],
                    nvfp4_dequant(raw["weight"], raw["weight_scale"], raw["weight_scale_2"]))

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        raw = self.tensors("model.language_model.embed_tokens.")
        flat = tokens.reshape(-1)
        out = torch.empty((flat.numel(), raw["weight"].shape[1] * 2), dtype=BF16)
        eps = float(self.tc.rms_norm_eps)
        for a in range(0, flat.numel(), 8192):
            idx = flat[a : a + 8192]
            x = nvfp4_dequant(raw["weight"][idx], raw["weight_scale"][idx], raw["weight_scale_2"], dtype=torch.float32)
            x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)
            out[a : a + 8192] = x.to(BF16)
        return out.view(*tokens.shape, -1)


def cmd_eval_official(args) -> None:
    """Fidelity of the vendor's NVFP4 checkpoint (served weight-only) against the BF16 teacher."""
    official = OfficialNvfp4(args.official)
    device = "cuda:0"
    ctx = Context(official, device)
    tokens = torch.load(args.work / "eval_tokens.pt")
    x = official.embed(tokens)
    for i in range(official.num_layers):
        layer = official.layer(i, device)
        x = run_layer(layer, x, ctx, i, 2)
        del layer
    teacher = torch.load(args.work / "eval_teacher_final.pt")
    m = fidelity(x, teacher, tokens, official.head(device), device, head_teacher=Source(args.bf16).head(device))
    clean = torch.load(args.work / "eval_clean_mask.pt")
    out = {"recipe": "official-nvfp4-w4a16", "all": summarize(m), "clean": summarize(subset(m, clean))}
    out.update(by_class(m, torch.load(args.work / "eval_classes.pt")))
    torch.save({"kl": m["kl"].float(), "agree": m["agree"], "nll_s": m["nll_s"].float(), "nll_t": m["nll_t"].float()},
               args.out.with_suffix(".pt"))
    labels = json.loads(args.labels.read_text()) if args.labels else None
    if labels:
        for label in sorted(set(labels)):
            rows = torch.zeros_like(clean)
            rows[[k for k, v in enumerate(labels) if v == label]] = True
            out[label] = summarize(subset(m, rows))
    write_json(args.out, out)
    log("eval official", out["all"])


def recipe_schemes(recipe: dict[str, Any], num_layers: int) -> list[tuple[str, str]]:
    attn = ["fp"] * num_layers
    mlp = ["fp"] * num_layers
    for scheme, layers in recipe.get("attn", {}).items():
        for i in layers:
            attn[i] = scheme
    for scheme, layers in recipe.get("mlp", {}).items():
        for i in layers:
            mlp[i] = scheme
    return list(zip(attn, mlp))


def cmd_eval(args) -> None:
    source = Source(args.bf16)
    device = "cuda:0"
    ctx = Context(source, device)
    recipe = json.loads(args.recipe.read_text())
    schemes = recipe_schemes(recipe, source.num_layers)
    tokens = torch.load(args.work / "eval_tokens.pt")
    x = torch.load(args.work / "eval_x00.pt")
    for i, (attn, mlp) in enumerate(schemes):
        layer = source.layer(i, device)
        apply_scheme(layer, i, attn, mlp, args.ar_dir, args.group_size)
        x = run_layer(layer, x, ctx, i, 2)
        del layer
    if args.save_hidden:
        torch.save(x, args.save_hidden)
    teacher = torch.load(args.work / "eval_teacher_final.pt")
    head = source.head(device)
    m = fidelity(x, teacher, tokens, head, device)
    out = {"recipe": recipe.get("name"), "all": summarize(m)}
    clean = torch.load(args.work / "eval_clean_mask.pt")
    out["clean"] = summarize(subset(m, clean))
    out.update(by_class(m, torch.load(args.work / "eval_classes.pt")))
    torch.save({"kl": m["kl"].float(), "agree": m["agree"], "nll_s": m["nll_s"].float(), "nll_t": m["nll_t"].float()},
               args.out.with_suffix(".pt"))
    labels = json.loads(args.labels.read_text()) if args.labels else None
    if labels:
        for label in sorted(set(labels)):
            rows = torch.zeros_like(clean)
            rows[[k for k, v in enumerate(labels) if v == label]] = True
            out[label] = summarize(subset(m, rows))
            out[label + ":clean"] = summarize(subset(m, rows & clean))
    write_json(args.out, out)
    log("eval", recipe.get("name"), out["all"])


def layer_bytes(tc, scheme: tuple[str, str], group_size: int) -> float:
    """Stored bytes of one decoder layer's projections for an (attn, mlp) scheme pair."""
    h, inter = int(tc.hidden_size), int(tc.intermediate_size)
    q_out = int(tc.num_attention_heads) * int(tc.head_dim)
    kv_out = int(tc.num_key_value_heads) * int(tc.head_dim)
    attn_params = h * (2 * q_out + 2 * kv_out) + q_out * h
    mlp_params = 3 * h * inter
    per_param = {"fp": 2.0, "w8": 1.0, "w8g": 1.0 + 2.0 / group_size, "w4rtn": 0.5 + 2.0 / group_size,
                 "w4ar": 0.5 + 2.0 / group_size}
    return attn_params * per_param[scheme[0]] + mlp_params * per_param[scheme[1]]


def cmd_plan(args) -> None:
    """Rank layers by measured end-to-end sensitivity and write candidate recipes."""
    source = Source(args.bf16)
    n = source.num_layers
    scan = json.loads(args.scan.read_text())
    key = (lambda r: r["kl_mean"]) if args.metric == "all" else (lambda r: r[args.metric]["kl_mean"])
    ranked = [r["layer"] for r in sorted(scan["rows"], key=key, reverse=True)]
    args.out.mkdir(parents=True, exist_ok=True)
    half = n // 2
    table = []

    def emit(name: str, w8_mlp: list[int], note: str) -> None:
        recipe = {"name": name, "note": note, "attn": {"w8": list(range(n))},
                  "mlp": {"w8": sorted(w8_mlp), "w4ar": sorted(set(range(n)) - set(w8_mlp))}}
        schemes = recipe_schemes(recipe, n)
        sizes = [layer_bytes(source.tc, pair, args.group_size) for pair in schemes]
        predicted = sum(key(r) for r in scan["rows"] if r["layer"] not in w8_mlp)
        write_json(args.out / f"{name}.json", recipe)
        table.append({"name": name, "w8_mlp_layers": len(w8_mlp), "decoder_gib": sum(sizes) / 2**30,
                      "first_half_gib": sum(sizes[:half]) / 2**30, "second_half_gib": sum(sizes[half:]) / 2**30,
                      "sum_of_single_layer_kl": predicted, "w8_mlp": sorted(w8_mlp)})

    for k in [int(x) for x in args.counts.split(",")]:
        emit(f"top{k:02d}", ranked[:k], f"MLP W8 on the {k} most sensitive layers ({args.metric} KL, {args.scan.name})")
    emit("first_half", list(range(half)), "MLP W8 on the first half of the layers (pipeline stage 0)")
    write_json(args.out / "plan.json", {"ranking": ranked, "metric": args.metric, "candidates": table})
    for row in table:
        log(row["name"], f"decoder {row['decoder_gib']:.2f} GiB (halves {row['first_half_gib']:.2f}/"
            f"{row['second_half_gib']:.2f}) sum KL {row['sum_of_single_layer_kl']:.5f}")


def layer_regex(layers: list[int], body: str) -> str:
    return "re:.*layers\\.(" + "|".join(str(i) for i in sorted(layers)) + ")\\." + body + "$"


ATTN_BODY = "self_attn\\.(q_proj|k_proj|v_proj|qkv_proj|o_proj|gate_proj|output_gate_proj)"
MLP_BODY = "mlp\\.(gate_proj|up_proj|gate_up_proj|down_proj)"


def quantization_config(schemes: list[tuple[str, str]], group_size: int) -> dict[str, Any]:
    def weights(bits: int, gs: int | None) -> dict[str, Any]:
        return {"actorder": None, "block_structure": None, "dynamic": False, "group_size": gs, "num_bits": bits,
                "observer": None, "observer_kwargs": {}, "strategy": "channel" if gs is None else "group",
                "symmetric": True, "type": "int"}

    groups: dict[str, Any] = {}

    def targets(attn_names: tuple[str, ...], mlp_names: tuple[str, ...]) -> list[str]:
        found = []
        attn_layers = [i for i, (a, _) in enumerate(schemes) if a in attn_names]
        mlp_layers = [i for i, (_, m) in enumerate(schemes) if m in mlp_names]
        if attn_layers:
            found.append(layer_regex(attn_layers, ATTN_BODY))
        if mlp_layers:
            found.append(layer_regex(mlp_layers, MLP_BODY))
        return found

    for name, found, w in (
        ("group_int8", targets(("w8",), ("w8",)), weights(8, None)),
        ("group_int8_grouped", targets(("w8g",), ("w8g",)), weights(8, group_size)),
        ("group_int4", targets(("w4rtn",), ("w4rtn", "w4ar")), weights(4, group_size)),
    ):
        if found:
            groups[name] = {"format": "pack-quantized", "input_activations": None, "output_activations": None,
                            "targets": found, "weights": w}
    return {"config_groups": groups, "format": "pack-quantized", "global_compression_ratio": None,
            "ignore": ["lm_head", "re:.*embed_tokens.*", "re:.*vision.*"], "kv_cache_scheme": None,
            "quant_method": "compressed-tensors", "quantization_status": "compressed"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def cmd_pool(args) -> None:
    """Shared files every recipe links to: unquantized tensors and the W8 (per-channel RTN) projections."""
    source = Source(args.bf16)
    device = args.device
    pool = args.pool
    pool.mkdir(parents=True, exist_ok=True)
    quantized = set()
    for i in range(source.num_layers):
        quantized.update(f"{LAYER_PREFIX}{i}.self_attn.{name}.weight" for name in ATT)
        quantized.update(f"{LAYER_PREFIX}{i}.mlp.{name}.weight" for name in MLP)
    by_file: dict[str, list[str]] = {}
    for key, fname in source.weight_map.items():
        if key not in quantized:
            by_file.setdefault(fname, []).append(key)
    for n, (fname, keys) in enumerate(sorted(by_file.items())):
        target = pool / f"base-{n:05d}.safetensors"
        if target.exists():
            continue
        tensors = {}
        with safe_open(str(source.dir / fname), framework="pt", device="cpu") as handle:
            for key in keys:
                tensors[key] = handle.get_tensor(key)
        save_file(tensors, str(target) + ".tmp", metadata={"format": "pt"})
        Path(str(target) + ".tmp").replace(target)
        log("base", fname, len(keys), "tensors")
        del tensors
    tag, gs = ("w8g", args.group_size) if args.grouped else ("w8", -1)
    for i in range(source.num_layers):
        targets = {"attn": pool / f"L{i:02d}.attn-{tag}.safetensors", "mlp": pool / f"L{i:02d}.mlp-{tag}.safetensors"}
        if all(t.exists() for t in targets.values()):
            continue
        weights = source.tensors(f"{LAYER_PREFIX}{i}.", device=device)
        for part, names in (("attn", ATT), ("mlp", MLP)):
            module = "self_attn" if part == "attn" else "mlp"
            tensors = {}
            for name in names:
                codes, scale = rtn_codes(weights[f"{module}.{name}.weight"], 8, gs)
                for key, value in pack_codes(codes, scale, 8).items():
                    tensors[f"{LAYER_PREFIX}{i}.{module}.{name}.{key}"] = value
            save_file(tensors, str(targets[part]) + ".tmp", metadata={"format": "pt"})
            Path(str(targets[part]) + ".tmp").replace(targets[part])
        log("pool layer", i)
        del weights


def cmd_assemble(args) -> None:
    """Compose a checkpoint directory for a recipe out of links to the pool and the tuned W4 files."""
    source = Source(args.bf16)
    recipe = json.loads(args.recipe.read_text())
    schemes = recipe_schemes(recipe, source.num_layers)
    bad = [i for i, (attn, mlp) in enumerate(schemes) if attn not in ("w8", "w8g") or mlp not in ("w8", "w8g", "w4ar")]
    if bad:
        raise SystemExit(f"assemble supports attn in (w8, w8g) and mlp in (w8, w8g, w4ar); offending layers: {bad}")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    links: dict[str, Path] = {}
    for base in sorted(args.pool.glob("base-*.safetensors")):
        links[f"model-{base.name}"] = base
    for i, (attn, mlp) in enumerate(schemes):
        links[f"model-L{i:02d}-attn-{attn}.safetensors"] = args.pool / f"L{i:02d}.attn-{attn}.safetensors"
        links[f"model-L{i:02d}-mlp-{mlp}.safetensors"] = (
            args.ar_dir / f"L{i:02d}.safetensors" if mlp == "w4ar" else args.pool / f"L{i:02d}.mlp-{mlp}.safetensors")
    for old in out.glob("model-*.safetensors"):
        old.unlink()
    for name, target in links.items():
        if not target.exists():
            raise SystemExit(f"missing {target}")
        (out / name).symlink_to(target.resolve())
    config = json.loads((source.dir / "config.json").read_text())
    config["quantization_config"] = quantization_config(schemes, args.group_size)
    write_json(out / "config.json", config)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                 "processor_config.json", "LICENSE", "USAGE_POLICY.md"):
        if (source.dir / name).exists():
            shutil.copy2(source.dir / name, out / name)
    shards = sorted(out.glob("model-*.safetensors"))
    write_json(out / "model.safetensors.index.json", ctp.build_safetensors_index_from_files(shards))
    total = sum(path.stat().st_size for path in shards)
    recipe["weights_bytes"] = total
    write_json(out / "recipe.json", recipe)
    # where each file of the folder comes from: local absolute paths, kept apart so recipe.json can be published
    write_json(out / "links.local.json", {name: str(target.resolve()) for name, target in sorted(links.items())})
    if args.hash:
        lines = [f"{sha256_file(path)}  {path.name}" for path in sorted(p for p in out.iterdir() if p.is_file())]
        (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    log("assembled", out, f"{total / 2**30:.2f} GiB in {len(shards)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bf16", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--group-size", type=int, default=32)
        p.add_argument("--ar-dir", type=Path, default=None)

    p = sub.add_parser("prep")
    common(p)
    p.add_argument("--calib", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--window", type=int, default=48)
    p.set_defaults(func=cmd_prep, out=None)
    p = sub.add_parser("verify")
    common(p)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--tolerance", type=float, default=0.02)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("teacher")
    common(p)
    p.add_argument("--boundaries", type=str, default="")
    p.add_argument("--batch", type=int, default=8)
    p.set_defaults(func=cmd_teacher)
    p = sub.add_parser("worker")
    common(p)
    p.add_argument("--layers", type=str, required=True)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--seqs-per-batch", type=int, default=4)
    p.add_argument("--val-seqs", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--settle", type=float, default=0.0)
    p.add_argument("--redo", action="store_true")
    p.set_defaults(func=cmd_worker)
    p = sub.add_parser("scan")
    common(p)
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--rows", type=str, default="2,7,10,13")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_scan)
    p = sub.add_parser("eval")
    common(p)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--save-hidden", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("classes")
    common(p)
    p.set_defaults(func=cmd_classes)
    p = sub.add_parser("eval-official")
    common(p)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_eval_official)
    p = sub.add_parser("plan")
    common(p)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--metric", choices=("target", "assistant", "text", "clean", "all"), default="target")
    p.add_argument("--counts", type=str, default="0,8,13,20,26,34,52")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("pool")
    common(p)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--grouped", action="store_true", help="W8 with one scale per group instead of per channel")
    p.set_defaults(func=cmd_pool)
    p = sub.add_parser("assemble")
    common(p)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hash", action="store_true")
    p.set_defaults(func=cmd_assemble)

    args = parser.parse_args()
    if args.cmd == "prep":
        args.out = args.work
    torch.manual_seed(0)
    args.func(args)


if __name__ == "__main__":
    main()
