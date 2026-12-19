#!/usr/bin/env python3
"""Evaluation, tuning and checkpoint assembly for Muse Glimmer recipes (builds on muse_glimmer_quant.py).

A recipe (JSON) assigns a scheme to each part of each decoder layer (``attn``, ``mlp``, or the finer ``attn_qkv``,
``attn_o``, ``attn_g``, ``mlp_gu``, ``mlp_d``) and to the embedding, the output head and the vision tower. Schemes:
  * ``fp`` (unquantized), ``fp32`` (unquantized, float32 arithmetic: the noise floor of the evaluation);
  * ``w<bits>`` (per channel) and ``w<bits>g<group>``, any width from 2 to 8 bits, round-to-nearest; a trailing ``a``
    selects an asymmetric grid with zero points (``w4g32a``); widths other than 4 and 8 use the dense
    compressed-tensors packing (served by vLLM's Humming kernel);
  * ``t:<dir>``: codes tuned with SignRound by ``tune`` (or ``muse_glimmer_quant.py worker``) and saved in ``<dir>``;
  * ``int4m``: Meta's INT4 tensors in the kernel layout (``muse_glimmer_int4.py convert``); with ``"base": "int4"`` the
    norms also come from Meta's INT4 package.
Evaluation reports agreement and KL against the BF16 teacher on target positions, including positions where the
teacher is decisive (top-1 margin of at least one nat), and the NLL of the real next token.

Subcommands: eval, scan, stream, tune, assemble.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muse_glimmer_quant as q  # noqa: E402
import muse_glimmer_int4 as i4  # noqa: E402

BF16 = torch.bfloat16
PARTS = {"attn": ("self_attn", q.ATT), "mlp": ("mlp", q.MLP), "gu": ("mlp", ("gate_proj", "up_proj")),
         "d": ("mlp", ("down_proj",)), "qkv": ("self_attn", ("q_proj", "k_proj", "v_proj")),
         "o": ("self_attn", ("o_proj",)), "g": ("self_attn", ("gate_proj",))}
# the finest split a vLLM checkpoint can carry: q/k/v and gate/up are fused layers there
LEAVES = ("qkv", "o", "g", "gu", "d")
ALIASES = {"w8g": "w8g32", "w4rtn": "w4g32", "w4ar": "t:ar"}
# the vendor's packed INT4 tensors in the kernel layout (scheme ``int4m``); set by ``--int4``
OFFICIAL: dict[str, Any] = {"dir": None, "reader": None}


def official() -> "i4.Official":
    if OFFICIAL["reader"] is None:
        if OFFICIAL["dir"] is None:
            raise SystemExit("this recipe uses the official INT4 tensors: pass --int4 <folder>")
        OFFICIAL["reader"] = i4.Official(OFFICIAL["dir"])
    return OFFICIAL["reader"]


def parse_scheme(scheme: str) -> dict[str, Any]:
    scheme = ALIASES.get(scheme, scheme)
    if scheme in ("fp", "fp32"):
        return {"kind": scheme, "name": scheme}
    if scheme.startswith("t:"):
        return {"kind": "tuned", "dir": scheme[2:], "name": scheme}
    if scheme == i4.SCHEME:
        return {"kind": "official", "name": scheme, "bits": 4, "group": i4.KERNEL_GROUP, "asym": False,
                "offset_group": i4.META_GROUP}
    m = re.fullmatch(r"w(\d)(?:g(\d+))?(a)?", scheme)
    if not m or not 2 <= int(m.group(1)) <= 8:
        raise ValueError(f"unknown scheme {scheme!r}")
    return {"kind": "rtn", "bits": int(m.group(1)), "group": int(m.group(2)) if m.group(2) else -1,
            "asym": bool(m.group(3)), "name": scheme}


def rtn_any(weight: torch.Tensor, bits: int, group: int, asym: bool = False):
    """Round-to-nearest codes for any width: (int8 codes in the signed range, BF16 scales, int8 zero points or None).

    Symmetric: the group maximum maps to ``qmax``. Asymmetric: the group minimum and maximum map to the ends of
    the signed range and the reconstruction is ``(code - zero_point) * scale``, as compressed-tensors stores it.
    """
    out_f, in_f = weight.shape
    g = in_f if group <= 0 else group
    x = weight.float().view(out_f, in_f // g, g)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not asym:
        scale = (x.abs().amax(-1) / qmax).to(BF16)
        safe = scale.float().clamp_min(1e-30).unsqueeze(-1)
        codes = (x / safe).round().clamp(qmin, qmax)
        return codes.to(torch.int8).view(out_f, in_f), scale, None
    lo, hi = x.amin(-1).clamp_max(0.0), x.amax(-1).clamp_min(0.0)
    scale = ((hi - lo) / (qmax - qmin)).to(BF16)
    safe = scale.float().clamp_min(1e-30)
    zero = (qmin - lo / safe).round().clamp(qmin, qmax)
    codes = ((x / safe.unsqueeze(-1)).round() + zero.unsqueeze(-1)).clamp(qmin, qmax)
    return codes.to(torch.int8).view(out_f, in_f), scale, zero.to(torch.int8)


def dequant_any(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor | None, dtype=BF16) -> torch.Tensor:
    out_f, in_f = codes.shape
    groups = scale.shape[1]
    c = codes.float().view(out_f, groups, in_f // groups)
    if zero is not None:
        c = c - zero.float().unsqueeze(-1)
    return (c * scale.float().unsqueeze(-1)).view(out_f, in_f).to(dtype)


def int_rtn(weight: torch.Tensor, bits: int, group: int, asym: bool = False) -> torch.Tensor:
    """Round-to-nearest reconstruction for any bit width."""
    return dequant_any(*rtn_any(weight, bits, group, asym), dtype=weight.dtype)


def pack_any(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor | None, bits: int) -> dict[str, torch.Tensor]:
    """compressed-tensors ``pack-quantized`` tensors for any width (dense packing; zero points packed along rows)."""
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32

    packed = pack_to_int32(codes, bits, packed_dim=1)
    if not torch.equal(unpack_from_int32(packed, bits, codes.shape, packed_dim=1), codes):
        raise RuntimeError("pack/unpack round trip changed the codes")
    out = {"weight_packed": packed.cpu(), "weight_scale": scale.to(BF16).cpu(),
           "weight_shape": torch.tensor(list(codes.shape), dtype=torch.int64)}
    if zero is not None:
        zp = pack_to_int32(zero, bits, packed_dim=0)
        if not torch.equal(unpack_from_int32(zp, bits, zero.shape, packed_dim=0), zero):
            raise RuntimeError("pack/unpack round trip changed the zero points")
        out["weight_zero_point"] = zp.cpu()
    return out


def unpack_any(tensors: dict[str, torch.Tensor], prefix: str, bits: int, device) -> torch.Tensor:
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    shape = torch.Size(int(v) for v in tensors[prefix + "weight_shape"])
    scale = tensors[prefix + "weight_scale"].to(device)
    codes = unpack_from_int32(tensors[prefix + "weight_packed"].to(device), bits, shape, packed_dim=1)
    zero = None
    if prefix + "weight_zero_point" in tensors:
        zero = unpack_from_int32(tensors[prefix + "weight_zero_point"].to(device), bits, scale.shape, packed_dim=0)
    return dequant_any(codes, scale, zero)


def plain_packing(spec: dict[str, Any]) -> bool:
    """True where the repo packer applies (symmetric, 4 or 8 bits): those files predate the other widths."""
    return spec["bits"] in (4, 8) and not spec.get("asym")


def tuned_meta(root: Path, name: str) -> dict[str, Any]:
    meta = root / name / "meta.json"
    return json.loads(meta.read_text()) if meta.exists() else {"bits": 4, "group": 32}


def part_weights(weights: dict[str, torch.Tensor], index: int, part: str, scheme: str, root: Path,
                 device) -> dict[str, torch.Tensor]:
    """Reconstructed weights of one sublayer part under a scheme (keys like ``mlp.gate_proj.weight``)."""
    module, names = PARTS[part]
    spec = parse_scheme(scheme)
    out = {}
    if spec["kind"] in ("fp", "fp32"):
        return {f"{module}.{n}.weight": weights[f"{module}.{n}.weight"] for n in names}
    if spec["kind"] == "official":
        return {f"{module}.{n}.weight": official().weight(f"{q.LAYER_PREFIX}{index}.{module}.{n}", str(device))
                for n in names}
    if spec["kind"] == "rtn":
        for n in names:
            w = weights[f"{module}.{n}.weight"]
            if plain_packing(spec):
                out[f"{module}.{n}.weight"] = q.dequant(*q.rtn_codes(w, spec["bits"], spec["group"]))
            else:
                out[f"{module}.{n}.weight"] = int_rtn(w, spec["bits"], spec["group"], spec["asym"])
        return out
    meta = tuned_meta(root, spec["dir"])
    path = root / spec["dir"] / f"L{index:02d}.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"{path}: tune layer {index} into {root / spec['dir']} first")
    tensors = {}
    with safe_open(str(path), framework="pt", device=str(device)) as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    for n in names:
        prefix = f"{q.LAYER_PREFIX}{index}.{module}.{n}."
        if prefix + "weight_packed" not in tensors:
            raise KeyError(f"{path} has no codes for {module}.{n}")
        out[f"{module}.{n}.weight"] = unpack_any(tensors, prefix, int(meta["bits"]), device)
    return out


def layer_plan(recipe: dict[str, Any], num_layers: int) -> list[dict[str, str]]:
    """Per layer: scheme of each leaf (qkv, o, g, gu, d). ``attn`` and ``mlp`` set all their leaves."""
    plan = [{leaf: "fp" for leaf in LEAVES} for _ in range(num_layers)]
    for key, parts in (("attn", ("qkv", "o", "g")), ("mlp", ("gu", "d")), ("mlp_gu", ("gu",)), ("mlp_d", ("d",)),
                       ("attn_qkv", ("qkv",)), ("attn_o", ("o",)), ("attn_g", ("g",))):
        for scheme, layers in recipe.get(key, {}).items():
            for i in layers:
                for p in parts:
                    plan[i][p] = scheme
    return plan


def build_layer(source: q.Source, index: int, schemes: dict[str, str], root: Path, device: str, base: str | None = None):
    """One decoder layer under a plan. ``base="int4"`` takes the four norms from the official INT4 checkpoint."""
    layer = source.layer(index, device)
    weights = {k: v for k, v in layer.state_dict().items()}
    if "fp32" in schemes.values():
        return layer.float()
    if base == "int4":
        for key, value in official().norms(f"{q.LAYER_PREFIX}{index}.", str(device)).items():
            getattr(layer, key.split(".")[0]).weight = torch.nn.Parameter(value, requires_grad=False)
    for part in LEAVES:
        if schemes[part] == "fp":
            continue
        for key, value in part_weights(weights, index, part, schemes[part], root, device).items():
            module, name, _ = key.split(".")
            getattr(getattr(layer, module), name).weight = torch.nn.Parameter(value, requires_grad=False)
    return layer


@torch.no_grad()
def fidelity(h_student, h_teacher, tokens, head_student: q.Head, head_teacher: q.Head, device: str,
             chunk: int = 1024) -> dict[str, torch.Tensor]:
    keys = ("kl", "agree", "margin", "nll_s", "nll_t")
    acc: dict[str, list] = {k: [] for k in keys}
    for s in range(h_student.shape[0]):
        for start in range(0, h_student.shape[1], chunk):
            lps = torch.log_softmax(head_student.logits(h_student[s, start : start + chunk].to(device)), dim=-1)
            lpt = torch.log_softmax(head_teacher.logits(h_teacher[s, start : start + chunk].to(device)), dim=-1)
            acc["kl"].append((lpt.exp() * (lpt - lps)).sum(-1).cpu())
            acc["agree"].append((lps.argmax(-1) == lpt.argmax(-1)).cpu())
            top2 = lpt.topk(2, dim=-1).values
            acc["margin"].append((top2[:, 0] - top2[:, 1]).cpu())
            labels = tokens[s, start + 1 : start + chunk + 1].to(device)
            n = labels.numel()
            if n:
                acc["nll_s"].append(-lps[:n].gather(-1, labels[:, None]).squeeze(-1).cpu())
                acc["nll_t"].append(-lpt[:n].gather(-1, labels[:, None]).squeeze(-1).cpu())
            del lps, lpt
    return {k: torch.cat(v) for k, v in acc.items()}


def summarize(m: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, float]:
    flat = mask.reshape(-1)
    lab = mask[:, :-1].reshape(-1)
    kl = m["kl"][flat].double().clamp_min(0)
    agree = m["agree"][flat]
    decisive = m["margin"][flat] >= 1.0
    return {
        "tokens": int(kl.numel()),
        "kl_mean": float(kl.mean()),
        "kl_median": float(kl.median()),
        "kl_p99": float(kl.quantile(0.99)),
        "top1_agree": float(agree.double().mean()),
        "decisive_tokens": int(decisive.sum()),
        "top1_agree_decisive": float(agree[decisive].double().mean()),
        "kl_mean_decisive": float(kl[decisive].mean()),
        "delta_nll": float(m["nll_s"][lab].double().mean() - m["nll_t"][lab].double().mean()),
    }


def report(m: dict[str, torch.Tensor], classes: torch.Tensor, labels: list[str] | None) -> dict[str, Any]:
    out = {"assistant": summarize(m, classes == 1), "text": summarize(m, classes == 2),
           "target": summarize(m, classes > 0), "prompt": summarize(m, classes == 0)}
    if labels:
        for label in sorted(set(labels)):
            rows = torch.zeros_like(classes, dtype=torch.bool)
            rows[[k for k, v in enumerate(labels) if v == label]] = True
            sel = rows & (classes > 0)
            if bool(sel.any()):
                out["target:" + label] = summarize(m, sel)
    return out


def embed_inputs(source: q.Source, tokens: torch.Tensor, scheme: str) -> torch.Tensor:
    spec = parse_scheme(scheme)
    key = "model.language_model.embed_tokens.weight"
    eps = float(source.tc.rms_norm_eps)
    flat = tokens.reshape(-1)
    if spec["kind"] == "official":
        packed, scale, offset = official().module(i4.EMBED)
        emb = None
        width = packed.shape[1] * 2
    else:
        emb = source.tensors(key, exact=True)[key]
        width = emb.shape[1]
    out = torch.empty((flat.numel(), width), dtype=BF16)
    for a in range(0, flat.numel(), 8192):
        idx = flat[a : a + 8192]
        if emb is None:
            rows = i4.kernel_dequant(i4.to_kernel_layout(packed[idx], scale[idx], offset[idx]), torch.float32)
        else:
            rows = emb[idx]
        if spec["kind"] == "rtn":
            rows = int_rtn(rows, spec["bits"], spec["group"])
        x = rows.float()
        out[a : a + 8192] = (x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)).to(BF16)
    return out.view(*tokens.shape, -1)


def student_head(source: q.Source, scheme: str, device: str, base: str | None = None) -> q.Head:
    head = source.head(device)
    spec = parse_scheme(scheme)
    if base == "int4":
        head.norm_weight = official().tensors("model.language_model.norm.", device)["weight"]
    if spec["kind"] == "official":
        packed, scale, offset = official().module(i4.HEAD)
        w = head.lm_weight
        for a in range(0, w.shape[0], 16384):
            part = i4.to_kernel_layout(packed[a : a + 16384].to(device), scale[a : a + 16384].to(device),
                                       offset[a : a + 16384].to(device))
            w[a : a + 16384] = i4.kernel_dequant(part)
    if spec["kind"] == "rtn":
        w = head.lm_weight
        step = 16384
        for a in range(0, w.shape[0], step):
            w[a : a + step] = q.dequant(*q.rtn_codes(w[a : a + step], spec["bits"], spec["group"]))
    return head


def cmd_eval(args) -> None:
    source = q.Source(args.bf16)
    device = "cuda:0"
    ctx = q.Context(source, device)
    recipe = json.loads(args.recipe.read_text())
    plan = layer_plan(recipe, source.num_layers)
    base = recipe.get("base")
    tokens = torch.load(args.work / "eval_tokens.pt")
    embed = recipe.get("embed", "fp")
    x = torch.load(args.work / "eval_x00.pt") if embed == "fp" else embed_inputs(source, tokens, embed)
    for i, schemes in enumerate(plan):
        layer = build_layer(source, i, schemes, args.root, device, base)
        x = q.run_layer(layer, x, ctx, i, 2)
        del layer
    teacher = torch.load(args.work / "eval_teacher_final.pt")
    head_t = source.head(device)
    head_s = (student_head(source, recipe.get("lm_head", "fp"), device, base)
              if recipe.get("lm_head", "fp") != "fp" or base else head_t)
    m = fidelity(x, teacher, tokens, head_s, head_t, device)
    classes = torch.load(args.work / "eval_classes.pt")
    labels = json.loads(args.labels.read_text()) if args.labels else None
    out = {"recipe": recipe.get("name"), **report(m, classes, labels)}
    q.write_json(args.out, out)
    torch.save({k: (v.float() if v.dtype != torch.bool else v) for k, v in m.items()}, args.out.with_suffix(".pt"))
    a = out["assistant"]
    q.log("eval", recipe.get("name"), f"assistant KL {a['kl_mean']:.5f} top1 {a['top1_agree']:.4f} "
          f"decisive {a['top1_agree_decisive']:.4f} | text KL {out['text']['kl_mean']:.5f}")


def cmd_scan(args) -> None:
    """One perturbed layer at a time over a base recipe (default: everything unquantized)."""
    source = q.Source(args.bf16)
    device = "cuda:0"
    ctx = q.Context(source, device)
    base = layer_plan(json.loads(args.base.read_text()) if args.base else {}, source.num_layers)
    rows = [int(r) for r in args.rows.split(",")]
    tokens = torch.load(args.work / "eval_tokens.pt")[rows]
    classes = torch.load(args.work / "eval_classes.pt")[rows]
    reference = torch.load(args.work / "eval_x00.pt")[rows].to(device)
    streams: list[torch.Tensor] = []
    for i in range(source.num_layers):
        t0 = time.time()
        changed = dict(base[i])
        for part in args.parts.split(","):
            for leaf in {"attn": ("qkv", "o", "g"), "mlp": ("gu", "d")}.get(part, (part,)):
                changed[leaf] = args.scheme
        fresh = q.run_layer(build_layer(source, i, changed, args.root, device), reference, ctx, i, 1)
        layer = build_layer(source, i, base[i], args.root, device)
        for j in range(len(streams)):
            streams[j] = q.run_layer(layer, streams[j], ctx, i, 1)
        reference = q.run_layer(layer, reference, ctx, i, 1)
        streams.append(fresh)
        del layer
        q.log(f"scan {args.parts}={args.scheme} layer {i:02d} {time.time() - t0:.1f}s")
    head = source.head(device)
    result = []
    for i, stream in enumerate(streams):
        m = fidelity(stream, reference, tokens, head, head, device)
        result.append({"layer": i, "layer_type": source.tc.layer_types[i], **report(m, classes, None)})
    q.write_json(args.out, {"parts": args.parts, "scheme": args.scheme, "eval_rows": rows, "rows": result})


def tune_layer(layer, x_all, y_all, ctx, index, scope, bits, group, iters, seqs_per_batch, val_seqs, seed,
               checks: int = 8):
    """SignRound on the projections in ``scope`` against the layer's full-precision output (whole block forward)."""
    device = ctx.device
    targets = [(module, name) for part in scope for module, names in [PARTS[part]] for name in names]
    linears = {(m_, n_): getattr(getattr(layer, m_), n_) for m_, n_ in targets}
    weights = {key: lin.weight.data for key, lin in linears.items()}
    gsize = {key: (w.shape[1] if group <= 0 else group) for key, w in weights.items()}
    for lin in linears.values():
        lin._parameters.pop("weight")

    def forward(x, current):
        for key, lin in linears.items():
            lin.weight = current[key]
        with torch.autocast("cuda", dtype=BF16):
            return q.mlp_part(layer, q.attn_part(layer, x, ctx, index))

    n_train = x_all.shape[0] - val_seqs
    x_val = x_all[n_train:].to(device)
    y_val = y_all[n_train:].to(device).float()
    denom = float((y_val - x_val.float()).pow(2).mean())

    @torch.no_grad()
    def val_error(current):
        total = 0.0
        for s in range(x_val.shape[0]):
            total += float((forward(x_val[s : s + 1], current).float() - y_val[s : s + 1]).pow(2).mean())
        return total / x_val.shape[0] / denom

    rtn = {key: q.rtn_codes(w, bits, group) if bits in (4, 8) else rtn_any(w, bits, group)[:2]
           for key, w in weights.items()}
    metrics: dict[str, Any] = {"val_denominator": denom}
    best = rtn
    best_err = metrics["val_rel_rtn"] = val_error({k: q.dequant(*v) for k, v in rtn.items()})
    best_iter = 0
    params = {key: q.SignRoundParam(w, bits, gsize[key]) for key, w in weights.items()}
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_train, generator=gen)
    cursor = 0
    trace = []
    t0 = time.time()
    check_every = max(1, iters // checks)
    for it in range(iters):
        if cursor + seqs_per_batch > n_train:
            order = torch.randperm(n_train, generator=gen)
            cursor = 0
        idx = order[cursor : cursor + seqs_per_batch]
        cursor += seqs_per_batch
        x = x_all[idx].to(device)
        y = y_all[idx].to(device).float()
        out = forward(x, {key: p.fake_quant() for key, p in params.items()})
        loss = F.mse_loss(out.float(), y)
        loss.backward()
        lr = (1.0 / iters) * (1.0 - it / iters)
        for p in params.values():
            p.step(lr)
        train_loss = float(loss.detach()) / denom
        del x, y, out, loss
        if (it + 1) % check_every == 0 or it == iters - 1:
            cand = {key: p.codes() for key, p in params.items()}
            err = val_error({k: q.dequant(*v) for k, v in cand.items()})
            trace.append([it + 1, train_loss, err])
            if err < best_err:
                best, best_err, best_iter = cand, err, it + 1
            del cand
    metrics.update({"train_seconds": time.time() - t0, "train_trace": trace, "val_rel_tuned": best_err,
                    "best_iter": best_iter})
    del params
    for key, lin in linears.items():
        lin.weight = torch.nn.Parameter(weights[key], requires_grad=False)
    torch.cuda.empty_cache()
    return best, metrics


def cmd_stream(args) -> None:
    """Full-precision calibration stream saved at layer boundaries, so tuning jobs can start mid-model."""
    source = q.Source(args.bf16)
    device = "cuda:0"
    ctx = q.Context(source, device)
    wanted = sorted(int(v) for v in args.boundaries.split(","))
    out = args.out or args.work
    out.mkdir(parents=True, exist_ok=True)
    x = torch.load(args.work / "calib_x00.pt")
    for i in range(wanted[-1]):
        teacher = source.layer(i, device)
        x = q.run_layer(teacher, x, ctx, i, args.batch)
        del teacher
        if i + 1 in wanted:
            torch.save(x, out / f"calib_x{i + 1:02d}.pt.tmp")
            (out / f"calib_x{i + 1:02d}.pt.tmp").replace(out / f"calib_x{i + 1:02d}.pt")
            q.log("stream boundary", i + 1, "saved")


def cmd_tune(args) -> None:
    source = q.Source(args.bf16)
    device = "cuda:0"
    ctx = q.Context(source, device)
    layers = [int(v) for v in args.layers.split(",")] if "," in args.layers or "-" not in args.layers else \
        list(range(int(args.layers.split("-")[0]), int(args.layers.split("-")[1]) + 1))
    scope = args.scope.split(",")
    out_dir = args.root / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    q.write_json(out_dir / "meta.json", {"bits": args.bits, "group": args.group, "scope": scope, "iters": args.iters,
                                         "fixed": {"attn": args.attn_fixed, "mlp": args.mlp_fixed}})
    first = max(k for k in range(layers[0] + 1) if (args.work / f"calib_x{k:02d}.pt").exists())
    x = torch.load(args.work / f"calib_x{first:02d}.pt")
    for i in range(first, layers[-1] + 1):
        t0 = time.time()
        teacher = source.layer(i, device)
        y = q.run_layer(teacher, x, ctx, i, args.batch)
        del teacher
        done = out_dir / f"L{i:02d}.json"
        if i in layers and not done.exists():
            fixed = {"qkv": args.attn_fixed, "o": args.attn_fixed, "g": args.attn_fixed, "gu": args.mlp_fixed,
                     "d": args.mlp_fixed}
            for part in scope:
                for sub in {"attn": ("qkv", "o", "g"), "mlp": ("gu", "d")}.get(part, (part,)):
                    fixed[sub] = "fp"
            layer = build_layer(source, i, fixed, args.root, device)
            result, metrics = tune_layer(layer, x, y, ctx, i, scope, args.bits, args.group, args.iters,
                                         args.seqs_per_batch, args.val_seqs, args.seed + i)
            tensors = {}
            for (module, name), (codes, scale) in result.items():
                for key, value in pack_any(codes, scale, None, args.bits).items():
                    tensors[f"{q.LAYER_PREFIX}{i}.{module}.{name}.{key}"] = value
            save_file(tensors, str(out_dir / f"L{i:02d}.safetensors.tmp"), metadata={"format": "pt"})
            (out_dir / f"L{i:02d}.safetensors.tmp").replace(out_dir / f"L{i:02d}.safetensors")
            metrics.update({"layer": i, "total_seconds": time.time() - t0})
            q.write_json(done, metrics)
            q.log(f"tune {args.name} layer {i:02d} rtn {metrics['val_rel_rtn']:.3e} tuned {metrics['val_rel_tuned']:.3e} "
                  f"best {metrics['best_iter']} train {metrics['train_seconds']:.0f}s")
            del layer, result, tensors
        x = y
        torch.cuda.empty_cache()


def group_key(scheme: str, root: Path) -> tuple[int, int, bool, int] | None:
    """(bits, group, asymmetric, offset group). The last one is non-zero for the vendor's fractional-offset tensors."""
    spec = parse_scheme(scheme)
    if spec["kind"] == "rtn":
        return spec["bits"], spec["group"], spec["asym"], 0
    if spec["kind"] == "official":
        return spec["bits"], spec["group"], False, spec["offset_group"]
    if spec["kind"] == "tuned":
        meta = tuned_meta(root, spec["dir"])
        return int(meta["bits"]), int(meta["group"]), bool(meta.get("asym", False)), 0
    return None


BODIES = {"qkv": "self_attn\\.(q_proj|k_proj|v_proj|qkv_proj)", "o": "self_attn\\.o_proj",
          "g": "self_attn\\.(gate_proj|output_gate_proj)", "gu": "mlp\\.(gate_proj|up_proj|gate_up_proj)",
          "d": "mlp\\.down_proj"}


# projections of the vision tower that vLLM builds as quantizable layers (checkpoint names and vLLM names)
VISION_LINEAR = re.compile(r"model\.vision_tower\.layers\.\d+\.(attn\.(q_proj|k_proj|v_proj|proj)|mlp\.(fc1|fc2))\.weight$")
VISION_TARGET = "re:.*vision_(tower|encoder).*\\.(q_proj|k_proj|v_proj|qkv_proj|proj|o_proj|fc1|fc2|c_fc|c_proj)$"
VISION_IGNORE = ["re:.*vision_(adapter|projection).*", "re:.*(patch_embedd|conv1_linear).*"]


def quantization_config(plan: list[dict[str, str]], embed: str, lm_head: str, root: Path,
                        vision: str = "fp") -> dict[str, Any]:
    by_group: dict[tuple[int, int, bool, int], list[str]] = {}
    ignore = ["re:.*vision.*"]
    if vision == i4.SCHEME:
        # the vendor's vision tower: fused query/key/value in 8 bits, output projection and first MLP matrix in
        # 4 bits (all three with a per-group offset), second MLP matrix in plain 8 bits
        ignore = list(VISION_IGNORE)
        tower = "re:.*vision_(tower|encoder).*"
        g = i4.VISION_GROUP
        by_group[(8, g, False, g)] = [tower + "attn\\.(q_proj|k_proj|v_proj|qkv_proj)$"]
        by_group[(4, g, False, g)] = [tower + "(attn\\.(proj|o_proj)|mlp\\.(fc1|c_fc))$"]
        by_group[(8, g, False, 0)] = [tower + "mlp\\.(fc2|c_proj)$"]
    elif group_key(vision, root) is not None:
        ignore = list(VISION_IGNORE)
        by_group[group_key(vision, root)] = [VISION_TARGET]
    for part, body in BODIES.items():
        by_scheme: dict[str, list[int]] = {}
        for i, schemes in enumerate(plan):
            by_scheme.setdefault(schemes[part], []).append(i)
        for scheme, layers in by_scheme.items():
            key = group_key(scheme, root)
            if key is None:
                ignore.append(q.layer_regex(layers, body))
            else:
                by_group.setdefault(key, []).append(q.layer_regex(layers, body))
    for name, scheme, pattern in (("embed", embed, "re:.*embed_tokens$"), ("lm_head", lm_head, "re:.*lm_head$")):
        key = group_key(scheme, root)
        if key is None:
            ignore.append("lm_head" if name == "lm_head" else "re:.*embed_tokens.*")
        else:
            by_group.setdefault(key, []).append(pattern)
    groups = {}
    for (bits, group, asym, offset), targets in sorted(by_group.items()):
        label = (f"group_int{bits}_" + ("channel" if group <= 0 else f"g{group}") + ("_zp" if asym else "")
                 + (f"_off{offset}" if offset else ""))
        groups[label] = {"format": "pack-quantized", "input_activations": None, "output_activations": None,
                         "targets": targets,
                         "weights": {"actorder": None, "block_structure": None, "dynamic": False,
                                     "group_size": None if group <= 0 else group, "num_bits": bits, "observer": None,
                                     "observer_kwargs": {"offset_group": offset} if offset else {},
                                     "strategy": "channel" if group <= 0 else "group",
                                     "symmetric": not asym, "type": "int"}}
    return {"config_groups": groups, "format": "pack-quantized", "global_compression_ratio": None, "ignore": ignore,
            "kv_cache_scheme": None, "quant_method": "compressed-tensors", "quantization_status": "compressed"}


def pool_file(source: q.Source, pool: Path, index: int, part: str, scheme: str, device: str) -> Path:
    """Pool file with one sublayer part in an RTN scheme or unquantized; built on first use."""
    spec = parse_scheme(scheme)
    path = pool / f"L{index:02d}.{part}-{spec['name']}.safetensors"
    if path.exists():
        return path
    if spec["kind"] == "official":
        raise SystemExit(f"{path} is missing: run muse_glimmer_int4.py convert first")
    module, names = PARTS[part]
    tensors = {}
    for name in names:
        key = f"{q.LAYER_PREFIX}{index}.{module}.{name}.weight"
        w = source.tensors(key, device=device, exact=True)[key]
        if spec["kind"] == "fp":
            tensors[key] = w.cpu()
        else:
            if plain_packing(spec):
                packed = q.pack_codes(*q.rtn_codes(w, spec["bits"], spec["group"]), spec["bits"])
            else:
                packed = pack_any(*rtn_any(w, spec["bits"], spec["group"], spec["asym"]), spec["bits"])
            for k2, value in packed.items():
                tensors[f"{q.LAYER_PREFIX}{index}.{module}.{name}.{k2}"] = value
    save_file(tensors, str(path) + ".tmp", metadata={"format": "pt"})
    Path(str(path) + ".tmp").replace(path)
    return path


def vocab_file(source: q.Source, pool: Path, which: str, scheme: str, device: str) -> Path:
    spec = parse_scheme(scheme)
    path = pool / f"vocab.{which}-{spec['name']}.safetensors"
    if path.exists():
        return path
    if spec["kind"] == "official":
        raise SystemExit(f"{path} is missing: run muse_glimmer_int4.py convert first")
    key = "lm_head.weight" if which == "lm_head" else "model.language_model.embed_tokens.weight"
    w = source.tensors(key, device="cpu", exact=True)[key]
    if spec["kind"] == "fp":
        tensors = {key: w}
    else:
        codes, scales = [], []
        for a in range(0, w.shape[0], 16384):
            c, s = q.rtn_codes(w[a : a + 16384].to(device), spec["bits"], spec["group"])
            codes.append(c.cpu())
            scales.append(s.cpu())
        packed = q.pack_codes(torch.cat(codes), torch.cat(scales), spec["bits"])
        tensors = {f"{key[: -len('weight')]}{k2}": value for k2, value in packed.items()}
    save_file(tensors, str(path) + ".tmp", metadata={"format": "pt"})
    Path(str(path) + ".tmp").replace(path)
    return path


def vision_file(source: q.Source, pool: Path, scheme: str, device: str) -> Path:
    """Pool file with the quantizable projections of the vision tower in an RTN scheme; built on first use."""
    spec = parse_scheme(scheme)
    path = pool / f"vision-{spec['name']}.safetensors"
    if path.exists():
        return path
    tensors = {}
    for key in sorted(k for k in source.weight_map if VISION_LINEAR.match(k)):
        w = source.tensors(key, device=device, exact=True)[key]
        if plain_packing(spec):
            packed = q.pack_codes(*q.rtn_codes(w, spec["bits"], spec["group"]), spec["bits"])
        else:
            packed = pack_any(*rtn_any(w, spec["bits"], spec["group"], spec["asym"]), spec["bits"])
        for k2, value in packed.items():
            tensors[key[: -len("weight")] + k2] = value
    save_file(tensors, str(path) + ".tmp", metadata={"format": "pt"})
    Path(str(path) + ".tmp").replace(path)
    return path


def core_files(source: q.Source, pool: Path, drop_vision: bool = False, drop_norms: bool = False) -> list[Path]:
    """Unquantized tensors other than the decoder projections, the embedding and the output head.

    ``drop_vision`` leaves out the vision projections too (for recipes that quantize them); ``drop_norms`` leaves out
    the language-model norms (for recipes that take them from the official INT4 checkpoint). Each combination is its
    own set of files.
    """
    stem = "core" + ("nn" if drop_norms else "") + ("nv" if drop_vision else "")
    marker = pool / f"{stem}.done"
    skip = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
    if drop_vision:
        skip.update(k for k in source.weight_map if VISION_LINEAR.match(k))
    if drop_norms:
        skip.update(k for k in source.weight_map if k.startswith("model.language_model.") and k.endswith("norm.weight"))
    for i in range(source.num_layers):
        skip.update(f"{q.LAYER_PREFIX}{i}.self_attn.{n}.weight" for n in q.ATT)
        skip.update(f"{q.LAYER_PREFIX}{i}.mlp.{n}.weight" for n in q.MLP)
    if not marker.exists():
        by_file: dict[str, list[str]] = {}
        for key, fname in source.weight_map.items():
            if key not in skip:
                by_file.setdefault(fname, []).append(key)
        for n, (fname, keys) in enumerate(sorted(by_file.items())):
            tensors = {}
            with safe_open(str(source.dir / fname), framework="pt", device="cpu") as handle:
                for key in keys:
                    tensors[key] = handle.get_tensor(key)
            if tensors:
                save_file(tensors, str(pool / f"{stem}-{n:05d}.safetensors"), metadata={"format": "pt"})
        marker.write_text("ok\n")
    return sorted(pool.glob(f"{stem}-*.safetensors"))


def cmd_assemble(args) -> None:
    source = q.Source(args.bf16)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    recipe = json.loads(args.recipe.read_text())
    plan = layer_plan(recipe, source.num_layers)
    embed, lm_head = recipe.get("embed", "fp"), recipe.get("lm_head", "fp")
    vision = recipe.get("vision", "fp")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base = recipe.get("base")
    links: dict[str, Path] = {}
    if vision == i4.SCHEME:
        # everything outside the decoder projections comes from the official checkpoint
        if base != "int4":
            raise SystemExit('"vision": "int4m" needs "base": "int4"')
        for name in (f"vision-{i4.SCHEME}.safetensors", f"visionmisc-{i4.SCHEME}.safetensors"):
            if not (args.pool / name).exists():
                raise SystemExit(f"{args.pool / name} is missing: run muse_glimmer_int4.py convert first")
            links[f"model-{name}"] = args.pool / name
    else:
        links = {f"model-{p.name}": p for p in core_files(source, args.pool, drop_vision=vision != "fp",
                                                          drop_norms=base == "int4")}
    if base == "int4":
        norms = args.pool / f"norms-{i4.SCHEME}.safetensors"
        if not norms.exists():
            raise SystemExit(f"{norms} is missing: run muse_glimmer_int4.py convert first")
        links[f"model-{norms.name}"] = norms
    if vision not in ("fp", i4.SCHEME):
        links[f"model-vision-{vision}.safetensors"] = vision_file(source, args.pool, vision, device)
    links[f"model-vocab-embed-{embed}.safetensors".replace(":", "_")] = vocab_file(source, args.pool, "embed", embed, device)
    links[f"model-vocab-lm_head-{lm_head}.safetensors".replace(":", "_")] = vocab_file(source, args.pool, "lm_head", lm_head, device)
    for i, schemes in enumerate(plan):
        tuned_done: set[str] = set()
        for part in LEAVES:
            spec = parse_scheme(schemes[part])
            if spec["kind"] == "tuned":
                path = args.root / spec["dir"] / f"L{i:02d}.safetensors"
                with safe_open(str(path), framework="pt") as handle:
                    have = set(handle.keys())
                module, names = PARTS[part]
                missing = [n for n in names if f"{q.LAYER_PREFIX}{i}.{module}.{n}.weight_packed" not in have]
                if missing:
                    raise SystemExit(f"{path} lacks {missing}")
                tuned_done.add(spec["dir"])
                links[f"model-L{i:02d}-{spec['dir']}.safetensors"] = path
            else:
                links[f"model-L{i:02d}-{part}-{spec['name']}.safetensors"] = pool_file(source, args.pool, i, part, schemes[part], device)
        # a tuned file may carry more projections than this recipe takes from it: that would load twice
        for name in tuned_done:
            path = args.root / name / f"L{i:02d}.safetensors"
            with safe_open(str(path), framework="pt") as handle:
                parts_in_file = {k.split(".")[4] + "." + k.split(".")[5] for k in handle.keys()}
            wanted = {f"{PARTS[p][0]}.{n}" for p in LEAVES if parse_scheme(schemes[p]).get("dir") == name
                      for n in PARTS[p][1]}
            if parts_in_file - wanted:
                raise SystemExit(f"layer {i}: {name} holds {sorted(parts_in_file - wanted)} that the recipe assigns elsewhere")
    for old in out.glob("model-*.safetensors"):
        old.unlink()
    for name, target in links.items():
        (out / name).symlink_to(target.resolve())
    config = json.loads((source.dir / "config.json").read_text())
    config["quantization_config"] = quantization_config(plan, embed, lm_head, args.root, vision)
    q.write_json(out / "config.json", config)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                 "processor_config.json", "LICENSE", "USAGE_POLICY.md"):
        if (source.dir / name).exists():
            shutil.copy2(source.dir / name, out / name)
    shards = sorted(out.glob("model-*.safetensors"))
    q.write_json(out / "model.safetensors.index.json", q.ctp.build_safetensors_index_from_files(shards))
    total = sum(p.stat().st_size for p in shards)
    recipe["weights_bytes"] = total
    q.write_json(out / "recipe.json", recipe)
    # where each file of the folder comes from: local absolute paths, kept apart so recipe.json can be published
    q.write_json(out / "links.local.json", {name: str(target.resolve()) for name, target in sorted(links.items())})
    q.log("assembled", out, f"{total / 2**30:.2f} GiB in {len(shards)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bf16", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--root", type=Path, required=True, help="folder that holds the tuned-code folders (ar, ...)")
        p.add_argument("--int4", type=Path, default=None, help="official packed INT4 checkpoint (scheme int4m)")

    p = sub.add_parser("eval")
    common(p)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("scan")
    common(p)
    p.add_argument("--base", type=Path, default=None)
    p.add_argument("--parts", type=str, required=True, help="comma list of attn,gu,d")
    p.add_argument("--scheme", type=str, required=True)
    p.add_argument("--rows", type=str, default="2,7,8,12,15")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_scan)
    p = sub.add_parser("tune")
    common(p)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--layers", type=str, required=True)
    p.add_argument("--scope", type=str, default="mlp", help="comma list of attn,mlp")
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--seqs-per-batch", type=int, default=4)
    p.add_argument("--val-seqs", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attn-fixed", type=str, default="fp")
    p.add_argument("--mlp-fixed", type=str, default="fp")
    p.set_defaults(func=cmd_tune)
    p = sub.add_parser("stream")
    common(p)
    p.add_argument("--boundaries", type=str, required=True, help="comma list of layer indices to save the stream at")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.set_defaults(func=cmd_stream)
    p = sub.add_parser("assemble")
    common(p)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_assemble)
    args = parser.parse_args()
    OFFICIAL["dir"] = args.int4
    torch.manual_seed(0)
    args.func(args)


if __name__ == "__main__":
    main()
