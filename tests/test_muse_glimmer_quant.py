"""Math and config checks for scripts/muse_glimmer_quant.py (no model weights needed)."""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path

try:
    import torch
    import safetensors  # noqa: F401
except Exception:  # pragma: no cover - optional heavy dependencies
    torch = None

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "muse_glimmer_quant.py"


def load_module():
    spec = importlib.util.spec_from_file_location("muse_glimmer_quant", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["muse_glimmer_quant"] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "torch/safetensors not installed")
class MuseGlimmerQuantMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_module()
        torch.manual_seed(0)
        cls.w = (torch.randn(24, 64) * 0.05).to(torch.bfloat16)

    def test_signround_at_start_equals_rtn(self):
        param = self.m.SignRoundParam(self.w, 4, 32)
        codes, scale = param.codes()
        ref_codes, ref_scale = self.m.rtn_codes(self.w, 4, 32)
        self.assertTrue(torch.equal(codes, ref_codes))
        self.assertTrue(torch.equal(scale.float(), ref_scale.float()))

    def test_fake_quant_matches_packed_dequant(self):
        param = self.m.SignRoundParam(self.w, 4, 32)
        with torch.no_grad():
            param.v.uniform_(-0.5, 0.5)
            param.ms.uniform_(0.6, 1.0)
            param.xs.uniform_(0.6, 1.0)
        fake = param.fake_quant().detach()
        codes, scale = param.codes()
        self.assertLessEqual(int(codes.max()), 7)
        self.assertGreaterEqual(int(codes.min()), -8)
        tensors = {"p." + k: v for k, v in self.m.pack_codes(codes, scale, 4).items()}
        back = self.m.unpack_dequant(tensors, "p.", 4, "cpu")
        self.assertTrue(torch.equal(back, fake.to(torch.bfloat16)))

    def test_signround_best_iterate_beats_rtn_on_correlated_inputs(self):
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(768, 6, generator=gen) @ torch.randn(6, 64, generator=gen)
        x = x + 0.05 * torch.randn(768, 64, generator=gen)
        target = x @ self.w.float().T
        param = self.m.SignRoundParam(self.w, 4, 32)

        def err():
            with torch.no_grad():
                return float((x @ self.m.dequant(*param.codes()).float().T - target).pow(2).mean())

        rtn = best = err()
        iters = 80
        for it in range(iters):
            loss = (x @ param.fake_quant().T - target).pow(2).mean()
            loss.backward()
            param.step((1.0 / iters) * (1.0 - it / iters))
            if (it + 1) % 10 == 0:
                best = min(best, err())
        self.assertLess(best, 0.8 * rtn)
        self.assertLessEqual(float(param.v.abs().max()), 0.5)

    def test_w8_per_channel_roundtrip(self):
        codes, scale = self.m.rtn_codes(self.w, 8, -1)
        self.assertEqual(tuple(scale.shape), (24, 1))
        tensors = {"p." + k: v for k, v in self.m.pack_codes(codes, scale, 8).items()}
        back = self.m.unpack_dequant(tensors, "p.", 8, "cpu")
        rel = float((back.float() - self.w.float()).abs().max() / self.w.float().abs().max())
        self.assertLess(rel, 0.02)

    def test_recipe_and_config_targets(self):
        recipe = {"attn": {"w8": [0, 1, 2, 3]}, "mlp": {"w8": [0, 3], "w4ar": [1, 2]}}
        schemes = self.m.recipe_schemes(recipe, 4)
        self.assertEqual(schemes, [("w8", "w8"), ("w8", "w4ar"), ("w8", "w4ar"), ("w8", "w8")])
        cfg = self.m.quantization_config(schemes, 32)
        g8 = [re.compile(t[3:]) for t in cfg["config_groups"]["group_int8"]["targets"]]
        g4 = [re.compile(t[3:]) for t in cfg["config_groups"]["group_int4"]["targets"]]

        def hit(patterns, name):
            return any(p.match(name) for p in patterns)

        for name in ("model.language_model.layers.1.self_attn.q_proj", "language_model.model.layers.1.self_attn.qkv_proj",
                     "language_model.model.layers.2.self_attn.output_gate_proj",
                     "model.language_model.layers.3.mlp.down_proj", "language_model.model.layers.0.mlp.gate_up_proj"):
            self.assertTrue(hit(g8, name), name)
            self.assertFalse(hit(g4, name), name)
        for name in ("model.language_model.layers.1.mlp.gate_proj", "language_model.model.layers.2.mlp.gate_up_proj",
                     "model.language_model.layers.2.mlp.down_proj"):
            self.assertTrue(hit(g4, name), name)
            self.assertFalse(hit(g8, name), name)
        for name in ("model.language_model.layers.10.mlp.down_proj", "model.language_model.layers.13.self_attn.q_proj"):
            self.assertFalse(hit(g8, name) or hit(g4, name), name)
        self.assertEqual(cfg["config_groups"]["group_int4"]["weights"]["group_size"], 32)
        self.assertIsNone(cfg["config_groups"]["group_int8"]["weights"]["group_size"])
        self.assertEqual(cfg["config_groups"]["group_int8"]["weights"]["strategy"], "channel")


    def test_grouped_w8_gets_its_own_config_group(self):
        schemes = [("w8g", "w8g"), ("w8g", "w4ar")]
        cfg = self.m.quantization_config(schemes, 32)
        grouped = cfg["config_groups"]["group_int8_grouped"]
        self.assertEqual(grouped["weights"]["num_bits"], 8)
        self.assertEqual(grouped["weights"]["group_size"], 32)
        self.assertEqual(grouped["weights"]["strategy"], "group")
        self.assertNotIn("group_int8", cfg["config_groups"])
        patterns = [re.compile(x[3:]) for x in grouped["targets"]]
        self.assertTrue(any(p.match("language_model.model.layers.1.self_attn.qkv_proj") for p in patterns))
        self.assertFalse(any(p.match("language_model.model.layers.1.mlp.down_proj") for p in patterns))
        codes, scale = self.m.rtn_codes(self.w, 8, 32)
        self.assertEqual(tuple(scale.shape), (24, 2))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(torch is None, "torch/safetensors not installed")
class MuseGlimmerQuantFiles(unittest.TestCase):
    def test_write_json_survives_a_parallel_writer(self):
        """Two tuning workers write the same meta.json at start-up; a shared temporary name made one of them crash."""
        import json
        import os
        import tempfile

        m = load_module()
        folder = Path(tempfile.mkdtemp())
        target = folder / "meta.json"
        # the other worker finished first and already moved a file with the old shared temporary name
        (folder / "meta.json.tmp").write_text("{}")
        (folder / "meta.json.tmp").replace(target)
        m.write_json(target, {"bits": 6})
        self.assertEqual(json.loads(target.read_text()), {"bits": 6})
        self.assertEqual(sorted(os.listdir(folder)), ["meta.json"])
        self.assertIn(str(os.getpid()), target.with_suffix(target.suffix + f".{os.getpid()}.tmp").name)
