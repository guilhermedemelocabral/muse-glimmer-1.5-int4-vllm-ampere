#!/usr/bin/env python3
"""Meta's packed INT4 checkpoint (``fractional_q4``) as compressed-tensors layers.

The official INT4 weights are ``W = (q + offset) * scale`` with unsigned 4-bit codes ``q``, one float16 scale and one
fractional float16 offset per group of 256 input columns. A symmetric int4 kernel computes ``u * scale`` with signed
codes ``u = q - 8``, so the same weight is

    W = u * scale + corr,    corr = (8 + offset) * scale    (constant inside each group)

and the product with an input ``x`` is the kernel's result plus ``group_sum(x) @ corr.T``: a matrix with one column per
group. The packed bytes are reused as they are (low nibble = even column is also the compressed-tensors layout), the
scales are repeated to the group size the kernel takes, and ``corr`` is stored next to them as ``weight_offset_corr``.
The only inexact step is the scale dtype: the kernel keeps scales in the activation dtype.

Subcommands:
  convert   pool files (one per layer part, plus embedding, output head and norms) from the official checkpoint
  convert-assistant  the official INT4 drafter in the same layout, as a loadable folder
  verify    converted pool files against the vendor's formula (pass/fail)
  eval      a vendor package (INT4 or NVFP4) against the BF16 teacher, same output as muse_glimmer_study.py eval

Sizes and groups come from the checkpoint; nothing here depends on the number of layers or GPUs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muse_glimmer_quant as q  # noqa: E402

BF16 = torch.bfloat16
META_GROUP = 256  # group size of the official language-model tensors
KERNEL_GROUP = 128  # largest group the 4-bit kernel takes; the official scales are repeated to it
SCHEME = "int4m"
LEAVES = {"qkv": ("self_attn", ("q_proj", "k_proj", "v_proj")), "o": ("self_attn", ("o_proj",)),
          "g": ("self_attn", ("gate_proj",)), "gu": ("mlp", ("gate_proj", "up_proj")), "d": ("mlp", ("down_proj",))}
EMBED = "model.language_model.embed_tokens"
HEAD = "lm_head"


def official_dequant(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor, dtype=BF16) -> torch.Tensor:
    """The vendor's formula: ``((q + offset) * scale)`` per group, in float32, then cast."""
    n, k = packed.shape[0], packed.shape[1] * 2
    codes = torch.stack([packed & 0x0F, packed >> 4], -1).reshape(n, k).float()
    groups = scale.shape[1]
    w = (codes.view(n, groups, k // groups) + offset.float()[..., None]) * scale.float()[..., None]
    return w.view(n, k).to(dtype)


def to_kernel_layout(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor,
                     scale_dtype=BF16, kernel_group: int = KERNEL_GROUP) -> dict[str, torch.Tensor]:
    """compressed-tensors tensors of one official module: packed codes, repeated scales, per-group correction."""
    n, half = packed.shape
    k = half * 2
    group = k // scale.shape[1]
    if group % kernel_group or half % 4:
        raise ValueError(f"group {group} or width {k} does not fit the kernel layout")
    corr = (8.0 + offset.float()) * scale.float()
    return {
        "weight_packed": packed.contiguous().view(torch.int32),
        "weight_scale": scale.to(scale_dtype).repeat_interleave(group // kernel_group, dim=1),
        "weight_offset_corr": corr,
        "weight_shape": torch.tensor([n, k], dtype=torch.int64),
    }


def kernel_dequant(t: dict[str, torch.Tensor], dtype=BF16) -> torch.Tensor:
    """What the serving path computes from the converted tensors: ``u * scale + corr`` (float32, then cast)."""
    n, k = (int(v) for v in t["weight_shape"])
    packed = t["weight_packed"].contiguous().view(torch.uint8)
    codes = torch.stack([packed & 0x0F, packed >> 4], -1).reshape(n, k).float() - 8.0
    sg, cg = t["weight_scale"].shape[1], t["weight_offset_corr"].shape[1]
    w = codes.view(n, sg, k // sg) * t["weight_scale"].float()[..., None]
    w = w.view(n, cg, k // cg) + t["weight_offset_corr"].float()[..., None]
    return w.view(n, k).to(dtype)


class Official:
    """Reader of the official packed checkpoint."""

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.weight_map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]

    def tensors(self, prefix: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        by_file: dict[str, list[str]] = {}
        for key, fname in self.weight_map.items():
            if key.startswith(prefix):
                by_file.setdefault(fname, []).append(key)
        out: dict[str, torch.Tensor] = {}
        for fname, keys in by_file.items():
            with safe_open(str(self.dir / fname), framework="pt", device=device) as handle:
                for key in keys:
                    out[key[len(prefix):]] = handle.get_tensor(key)
        if not out:
            raise KeyError(f"no tensor matches {prefix!r}")
        return out

    def module(self, name: str, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.tensors(name + ".", device)
        return raw["weight_packed"], raw["weight_scale"], raw["weight_offset"]

    def weight(self, name: str, device: str = "cpu", serving: bool = True, dtype=BF16) -> torch.Tensor:
        """Weights of one module: as the serving path reconstructs them, or by the vendor's formula."""
        parts = self.module(name, device)
        return kernel_dequant(to_kernel_layout(*parts), dtype) if serving else official_dequant(*parts, dtype=dtype)

    def norms(self, prefix: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.tensors(prefix, device).items() if k.endswith("norm.weight")}


VISION_PREFIX = "model.vision_tower.layers."
VISION_GROUP = 32


def vision_affine_layout(packed: torch.Tensor, scale: torch.Tensor, low: torch.Tensor, bits: int) -> dict[str, torch.Tensor]:
    """Vision ``W = q * scale + min`` (unsigned 4-bit codes) as signed codes plus a per-group constant.

    ``bits=4`` reuses the packed bytes; ``bits=8`` stores the same sixteen levels as int8 codes, for projections
    that share a fused layer with 8-bit ones (query/key next to value).
    """
    n, half = packed.shape
    corr = 8.0 * scale.float() + low.float()
    if bits == 4:
        codes = packed.contiguous().view(torch.int32)
    else:
        q4 = torch.stack([packed & 0x0F, packed >> 4], -1).reshape(n, half * 2).to(torch.int16)
        codes = (q4 - 8 + 128).to(torch.uint8).contiguous().view(torch.int32)
    return {"weight_packed": codes, "weight_scale": scale.to(BF16), "weight_offset_corr": corr,
            "weight_shape": torch.tensor([n, half * 2], dtype=torch.int64)}


def vision_int8_layout(codes: torch.Tensor, scale: torch.Tensor, with_corr: bool) -> dict[str, torch.Tensor]:
    """Vision symmetric int8 codes in the packed layout (offset binary); a zero correction where the layer has one."""
    n, k = codes.shape
    out = {"weight_packed": (codes.to(torch.int16) + 128).to(torch.uint8).contiguous().view(torch.int32),
           "weight_scale": scale.to(BF16), "weight_shape": torch.tensor([n, k], dtype=torch.int64)}
    if with_corr:
        out["weight_offset_corr"] = torch.zeros((n, k // VISION_GROUP), dtype=torch.float32)
    return out


def convert_vision(official: "Official", pool: Path) -> None:
    """Vision tower of the official checkpoint: quantized projections in the kernel layout, everything else as stored."""
    quant, rest = {}, {}
    keys = [k for k in official.weight_map if not k.startswith("model.language_model.") and not k.startswith(HEAD)]
    handles: dict[str, Any] = {}
    def get(key):
        fname = official.weight_map[key]
        if fname not in handles:
            handles[fname] = safe_open(str(official.dir / fname), framework="pt")
        return handles[fname].get_tensor(key)
    modules = sorted({k.rsplit(".", 1)[0] for k in keys if k.endswith(".weight_scale")})
    done = set()
    for name in modules:
        leaf = name.rsplit(".", 1)[1]
        fused = leaf in ("q_proj", "k_proj", "v_proj")  # one fused 8-bit layer in the engine
        if f"{name}.weight_packed" in official.weight_map:
            t = vision_affine_layout(get(f"{name}.weight_packed"), get(f"{name}.weight_scale"), get(f"{name}.weight_min"),
                                     8 if fused else 4)
            done.update({f"{name}.weight_packed", f"{name}.weight_scale", f"{name}.weight_min"})
        else:
            t = vision_int8_layout(get(f"{name}.weight"), get(f"{name}.weight_scale"), with_corr=fused)
            done.update({f"{name}.weight", f"{name}.weight_scale"})
        for key, value in t.items():
            quant[f"{name}.{key}"] = value
    for key in keys:
        if key not in done:
            rest[key] = get(key)
    save_file(quant, str(pool / f"vision-{SCHEME}.safetensors"), metadata={"format": "pt"})
    save_file(rest, str(pool / f"visionmisc-{SCHEME}.safetensors"), metadata={"format": "pt"})
    q.log("vision:", len(modules), "quantized modules,", len(rest), "other tensors")


def vision_dequant(t: dict[str, torch.Tensor], bits: int) -> torch.Tensor:
    """Float32 weights the serving path reconstructs from a converted vision module."""
    n, k = (int(v) for v in t["weight_shape"])
    raw = t["weight_packed"].contiguous().view(torch.uint8)
    codes = (torch.stack([raw & 0x0F, raw >> 4], -1).reshape(n, k).float() - 8.0) if bits == 4 else raw.float() - 128.0
    w = codes.view(n, k // VISION_GROUP, VISION_GROUP) * t["weight_scale"].float()[..., None]
    if "weight_offset_corr" in t:
        w = w + t["weight_offset_corr"].float()[..., None]
    return w.view(n, k)


def pool_name(index: int, leaf: str) -> str:
    return f"L{index:02d}.{leaf}-{SCHEME}.safetensors"


def cmd_convert(args) -> None:
    official = Official(args.official)
    pool = args.pool
    pool.mkdir(parents=True, exist_ok=True)
    layers = sorted({int(k.split(".")[3]) for k in official.weight_map if k.startswith(q.LAYER_PREFIX)})
    for i in layers:
        for leaf, (module, names) in LEAVES.items():
            path = pool / pool_name(i, leaf)
            if path.exists():
                continue
            tensors = {}
            for name in names:
                full = f"{q.LAYER_PREFIX}{i}.{module}.{name}"
                for key, value in to_kernel_layout(*official.module(full)).items():
                    tensors[f"{full}.{key}"] = value
            save_file(tensors, str(path) + ".tmp", metadata={"format": "pt"})
            Path(str(path) + ".tmp").replace(path)
    for which, full in (("embed", EMBED), ("lm_head", HEAD)):
        path = pool / f"vocab.{which}-{SCHEME}.safetensors"
        if not path.exists():
            tensors = {f"{full}.{key}": value for key, value in to_kernel_layout(*official.module(full)).items()}
            save_file(tensors, str(path) + ".tmp", metadata={"format": "pt"})
            Path(str(path) + ".tmp").replace(path)
    # language-model norms as trained with the quantized weights (they differ slightly from the unquantized ones)
    norms = {}
    for key, fname in official.weight_map.items():
        if key.startswith("model.language_model.") and key.endswith("norm.weight"):
            with safe_open(str(official.dir / fname), framework="pt") as handle:
                norms[key] = handle.get_tensor(key)
    save_file(norms, str(pool / f"norms-{SCHEME}.safetensors"), metadata={"format": "pt"})
    if not (pool / f"vision-{SCHEME}.safetensors").exists():
        convert_vision(official, pool)
    q.log("converted", len(layers), "layers,", len(norms), "norm tensors into", pool)


ASSISTANT_TARGETS = ["re:(.*\\.)?fc$",
                     "re:.*\\.(q_proj|k_proj|v_proj|qkv_proj|o_proj|gate_proj|up_proj|gate_up_proj|down_proj)$"]
ASSISTANT_IGNORE = ["re:.*candidate_selector.*", "re:.*(attention_conv|mlp_conv).*", "re:.*embed_tokens.*", "lm_head"]


def offset_group_config(targets: list[str], ignore: list[str], group: int = KERNEL_GROUP,
                        offset_group: int = META_GROUP) -> dict[str, Any]:
    """compressed-tensors quantization_config with one 4-bit group whose tensors carry the per-group offset."""
    weights = {"actorder": None, "block_structure": None, "dynamic": False, "group_size": group, "num_bits": 4,
               "observer": None, "observer_kwargs": {"offset_group": offset_group}, "strategy": "group",
               "symmetric": True, "type": "int"}
    groups = {f"group_int4_g{group}_off{offset_group}": {"format": "pack-quantized", "input_activations": None,
                                                         "output_activations": None, "targets": targets,
                                                         "weights": weights}}
    return {"config_groups": groups, "format": "pack-quantized", "global_compression_ratio": None, "ignore": ignore,
            "kv_cache_scheme": None, "quant_method": "compressed-tensors", "quantization_status": "compressed"}


def cmd_convert_assistant(args) -> None:
    """The official INT4 drafter (one safetensors file) in the kernel layout, with a compressed-tensors config."""
    import shutil

    src, out = Path(args.official), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src / "model.safetensors"), framework="pt") as handle:
        keys = list(handle.keys())
        modules = sorted(k[: -len(".weight_packed")] for k in keys if k.endswith(".weight_packed"))
        done: set[str] = set()
        for name in modules:
            parts = [handle.get_tensor(f"{name}.{suffix}") for suffix in ("weight_packed", "weight_scale", "weight_offset")]
            for key, value in to_kernel_layout(*parts).items():
                tensors[f"{name}.{key}"] = value
            done.update(f"{name}.{suffix}" for suffix in ("weight_packed", "weight_scale", "weight_offset"))
        for key in keys:
            if key not in done:
                tensors[key] = handle.get_tensor(key)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = offset_group_config(ASSISTANT_TARGETS, ASSISTANT_IGNORE)
    q.write_json(out / "config.json", config)
    for name in ("LICENSE", "USAGE_POLICY.md"):
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    q.log("assistant:", len(modules), "converted modules,", len(tensors), "tensors in", out)


def _file_tensors(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}


def cmd_verify(args) -> None:
    """Converted pool files against the vendor's formula, module by module; exits non-zero on failure.

    Two errors per module, both relative to the largest weight of the module:
      algebra  the converted layout with float32 scales (must reproduce the vendor formula to rounding)
      served   the converted files as written (scales in BF16, what the kernel uses)
    """
    official = Official(args.official)
    pool = Path(args.pool)
    report: dict[str, Any] = {"algebra_max": 0.0, "served_max": 0.0, "served_rel_norm_max": 0.0, "modules": 0,
                              "worst_module": None}

    def check(name: str, ref: torch.Tensor, exact: torch.Tensor, served: torch.Tensor) -> None:
        scale = float(ref.abs().max())
        a = float((exact - ref).abs().max()) / scale
        b = float((served - ref).abs().max()) / scale
        rel = float((served - ref).norm() / ref.norm())
        report["modules"] += 1
        report["algebra_max"] = max(report["algebra_max"], a)
        if rel > report["served_rel_norm_max"]:
            report["worst_module"] = name
        report["served_max"] = max(report["served_max"], b)
        report["served_rel_norm_max"] = max(report["served_rel_norm_max"], rel)

    layers = sorted({int(k.split(".")[3]) for k in official.weight_map if k.startswith(q.LAYER_PREFIX)})
    if args.layers:
        layers = [i for i in layers if i in args.layers]
    for i in layers:
        for leaf, (module, names) in LEAVES.items():
            stored = _file_tensors(pool / pool_name(i, leaf))
            for n in names:
                name = f"{q.LAYER_PREFIX}{i}.{module}.{n}"
                parts = official.module(name)
                ref = official_dequant(*parts, dtype=torch.float32)
                exact = kernel_dequant(to_kernel_layout(*parts, scale_dtype=torch.float32), torch.float32)
                served = kernel_dequant({k[len(name) + 1:]: v for k, v in stored.items() if k.startswith(name + ".")},
                                        torch.float32)
                check(name, ref, exact, served)
    for which, name in (("embed", EMBED), ("lm_head", HEAD)):
        stored = _file_tensors(pool / f"vocab.{which}-{SCHEME}.safetensors")
        packed, scale, offset = official.module(name)
        rows = slice(None, None, args.vocab_stride)
        sub = {k[len(name) + 1:]: (v[rows] if v.dim() == 2 else v) for k, v in stored.items()}
        sub["weight_shape"] = torch.tensor([sub["weight_packed"].shape[0], packed.shape[1] * 2], dtype=torch.int64)
        parts = (packed[rows], scale[rows], offset[rows])
        check(name, official_dequant(*parts, dtype=torch.float32),
              kernel_dequant(to_kernel_layout(*parts, scale_dtype=torch.float32), torch.float32),
              kernel_dequant(sub, torch.float32))
    vision = pool / f"vision-{SCHEME}.safetensors"
    if vision.exists() and not args.skip_vision:
        stored = _file_tensors(vision)
        raw = {k: v for k, v in official.tensors("model.vision_tower.").items()}
        for name in sorted({k.rsplit(".", 1)[0] for k in raw if k.endswith(".weight_scale")}):
            full = "model.vision_tower." + name
            t = {k[len(full) + 1:]: v for k, v in stored.items() if k.startswith(full + ".")}
            leaf = name.rsplit(".", 1)[1]
            if f"{name}.weight_packed" in raw:
                p_, s_, m_ = raw[f"{name}.weight_packed"], raw[f"{name}.weight_scale"], raw[f"{name}.weight_min"]
                n_, k_ = p_.shape[0], p_.shape[1] * 2
                codes = torch.stack([p_ & 0x0F, p_ >> 4], -1).reshape(n_, k_).float()
                ref = (codes.view(n_, k_ // VISION_GROUP, VISION_GROUP) * s_.float()[..., None] + m_.float()[..., None]).view(n_, k_)
                bits = 8 if leaf in ("q_proj", "k_proj", "v_proj") else 4
                exact_t = vision_affine_layout(p_, s_, m_, bits)
            else:
                w_, s_ = raw[f"{name}.weight"], raw[f"{name}.weight_scale"]
                n_, k_ = w_.shape
                ref = (w_.float().view(n_, k_ // VISION_GROUP, VISION_GROUP) * s_.float()[..., None]).view(n_, k_)
                bits = 8
                exact_t = vision_int8_layout(w_, s_, with_corr=leaf in ("q_proj", "k_proj", "v_proj"))
            exact_t["weight_scale"] = s_.float()  # algebra check: float32 scales
            check(full, ref, vision_dequant(exact_t, bits), vision_dequant(t, bits))
    report["pass"] = report["algebra_max"] <= args.algebra_tol and report["served_rel_norm_max"] <= args.served_tol
    report["tolerances"] = {"algebra_max": args.algebra_tol, "served_rel_norm_max": args.served_tol}
    print(json.dumps(report, indent=1))
    if args.out:
        q.write_json(Path(args.out), report)
    if not report["pass"]:
        raise SystemExit("verification failed")


class VendorInt4(q.Source):
    """The vendor's INT4 package read with the vendor's formula, for evaluation against the BF16 teacher.

    Architecture and config come from the BF16 checkpoint; weights and norms from the INT4 package.
    ``act_int8`` also applies the per-token INT8 activation quantization the model was trained with.
    """

    def __init__(self, bf16_dir: Path, official_dir: Path, act_int8: bool = False):
        super().__init__(bf16_dir)
        self.official = Official(official_dir)
        self.dir = self.official.dir
        self.weight_map = self.official.weight_map
        self.act_int8 = act_int8

    @staticmethod
    def act8(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        scale = (xf.abs().amax(-1, keepdim=True) / 127.0).clamp_min(2.0 ** -24).to(torch.float16).float()
        return (torch.round(xf / scale).clamp(-127, 127) * scale).to(x.dtype)

    def layer(self, index: int, device: str):
        from accelerate import init_empty_weights
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

        prefix = f"{q.LAYER_PREFIX}{index}."
        raw = self.official.tensors(prefix, device)
        state = {k: v for k, v in raw.items() if "layernorm" in k}
        for module, names in (("self_attn", q.ATT), ("mlp", q.MLP)):
            for name in names:
                state[f"{module}.{name}.weight"] = self.official.weight(f"{prefix}{module}.{name}", device, serving=False)
        with init_empty_weights():
            layer = MuseGlimmerTextDecoderLayer(self.tc, index)
        layer.load_state_dict(state, assign=True, strict=True)
        layer.eval().requires_grad_(False)
        if self.act_int8:
            hook = lambda mod, args: (self.act8(args[0]),) + tuple(args[1:])
            for name in q.ATT:
                getattr(layer.self_attn, name).register_forward_pre_hook(hook)
            for name in q.MLP:
                getattr(layer.mlp, name).register_forward_pre_hook(hook)
        return layer

    def head(self, device: str) -> "q.Head":
        norm = self.official.tensors("model.language_model.norm.", device)["weight"]
        packed, scale, offset = self.official.module(HEAD)
        w = torch.empty((packed.shape[0], packed.shape[1] * 2), dtype=BF16, device=device)
        for a in range(0, packed.shape[0], 16384):
            w[a : a + 16384] = official_dequant(packed[a : a + 16384].to(device), scale[a : a + 16384].to(device),
                                                offset[a : a + 16384].to(device))
        head = q.Head(self.tc, norm, w)
        if self.act_int8:
            plain = head.final_norm
            head.final_norm = lambda hidden: self.act8(plain(hidden))
        return head

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        packed, scale, offset = self.official.module(EMBED)
        flat = tokens.reshape(-1)
        out = torch.empty((flat.numel(), packed.shape[1] * 2), dtype=BF16)
        eps = float(self.tc.rms_norm_eps)
        for a in range(0, flat.numel(), 8192):
            idx = flat[a : a + 8192]
            x = official_dequant(packed[idx], scale[idx], offset[idx], dtype=torch.float32)
            out[a : a + 8192] = (x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)).to(BF16)
        return out.view(*tokens.shape, -1)


def cmd_eval(args) -> None:
    """Fidelity of a vendor package (INT4 by its own formula, or NVFP4 weight-only) against the BF16 teacher.

    Writes the same per-position dump as ``muse_glimmer_study.py eval``, so ``muse_glimmer_paired.py`` compares it.
    """
    import muse_glimmer_study as study

    torch.manual_seed(0)
    device = "cuda:0"
    if args.format == "int4":
        model = VendorInt4(args.bf16, args.official, act_int8=args.act8)
    else:
        model = q.OfficialNvfp4(args.official)
    ctx = q.Context(model, device)
    tokens = torch.load(args.work / "eval_tokens.pt")
    x = model.embed(tokens)
    for i in range(model.num_layers):
        layer = model.layer(i, device)
        x = q.run_layer(layer, x, ctx, i, 2)
        del layer
    teacher = torch.load(args.work / "eval_teacher_final.pt")
    m = study.fidelity(x, teacher, tokens, model.head(device), q.Source(args.bf16).head(device), device)
    classes = torch.load(args.work / "eval_classes.pt")
    labels = json.loads(args.labels.read_text()) if args.labels else None
    name = f"vendor-{args.format}" + ("-a8" if args.format == "int4" and args.act8 else "")
    out = {"recipe": name, **study.report(m, classes, labels)}
    q.write_json(args.out, out)
    torch.save({k: (v.float() if v.dtype != torch.bool else v) for k, v in m.items()}, args.out.with_suffix(".pt"))
    a = out["assistant"]
    q.log("eval", name, f"assistant KL {a['kl_mean']:.5f} top1 {a['top1_agree']:.4f} dNLL {a['delta_nll']:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convert")
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.set_defaults(func=cmd_convert)
    p = sub.add_parser("convert-assistant")
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_convert_assistant)
    p = sub.add_parser("verify")
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True, help="folder written by `convert`")
    p.add_argument("--layers", type=lambda v: [int(x) for x in v.split(",")], default=None,
                   help="comma list; default: every layer")
    p.add_argument("--vocab-stride", type=int, default=1, help="check every n-th row of the embedding and output head")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--algebra-tol", type=float, default=1e-6)
    p.add_argument("--served-tol", type=float, default=5e-3)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("eval", help="vendor package against the BF16 teacher (needs a GPU and the prepared eval set)")
    p.add_argument("--format", choices=("int4", "nvfp4"), required=True)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--bf16", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True, help="folder with eval_tokens.pt, eval_classes.pt, eval_teacher_final.pt")
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--act8", action="store_true", help="int4 only: per-token INT8 activations, as in training")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_eval)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
