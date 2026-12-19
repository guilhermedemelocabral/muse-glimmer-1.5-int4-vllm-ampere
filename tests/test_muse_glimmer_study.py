"""Scheme parsing, layer planning and config generation of scripts/muse_glimmer_study.py."""

from __future__ import annotations

import importlib.util
import re
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import safetensors  # noqa: F401
except Exception:  # pragma: no cover - optional heavy dependencies
    torch = None

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_module():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("muse_glimmer_study", SCRIPTS / "muse_glimmer_study.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["muse_glimmer_study"] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "torch/safetensors not installed")
class MuseGlimmerStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = load_module()
        cls.root = Path(tempfile.mkdtemp())

    def test_parse_scheme(self):
        self.assertEqual(self.s.parse_scheme("w8g")["group"], 32)
        self.assertEqual(self.s.parse_scheme("w8")["group"], -1)
        self.assertEqual(self.s.parse_scheme("w8g128")["bits"], 8)
        self.assertEqual(self.s.parse_scheme("w4ar"), {"kind": "tuned", "dir": "ar", "name": "t:ar"})
        self.assertEqual(self.s.parse_scheme("fp")["kind"], "fp")
        with self.assertRaises(ValueError):
            self.s.parse_scheme("w8x")

    def test_layer_plan_leaves_and_overrides(self):
        plan = self.s.layer_plan({"attn": {"w8g128": [0, 1]}, "mlp": {"t:ar": [1]}, "attn_o": {"fp": [1]}}, 2)
        self.assertEqual(plan[0], {"qkv": "w8g128", "o": "w8g128", "g": "w8g128", "gu": "fp", "d": "fp"})
        self.assertEqual(plan[1], {"qkv": "w8g128", "o": "fp", "g": "w8g128", "gu": "t:ar", "d": "t:ar"})

    def test_int_rtn_matches_packer_for_eight_bits(self):
        torch.manual_seed(0)
        w = (torch.randn(8, 64) * 0.05).to(torch.bfloat16)
        ref = self.s.q.dequant(*self.s.q.rtn_codes(w, 8, 32))
        self.assertTrue(torch.equal(self.s.int_rtn(w, 8, 32), ref))

    def test_config_groups_ignore_and_vocab_targets(self):
        layers = list(range(4))
        plan = self.s.layer_plan({"attn": {"w8g128": layers[2:]}, "mlp": {"w8g128": layers[:2], "t:ar": layers[2:]}}, 4)
        cfg = self.s.quantization_config(plan, "w8g32", "w8g128", self.root)
        groups = cfg["config_groups"]
        self.assertEqual(set(groups), {"group_int4_g32", "group_int8_g32", "group_int8_g128"})
        self.assertIn("re:.*embed_tokens$", groups["group_int8_g32"]["targets"])
        self.assertIn("re:.*lm_head$", groups["group_int8_g128"]["targets"])

        def hit(targets, name):
            return any(re.compile(t[3:]).match(name) for t in targets)

        ignore = cfg["ignore"]
        # attention of layers 0-1 stays unquantized: it must be ignored, never left unmatched
        self.assertTrue(hit(ignore, "language_model.model.layers.1.self_attn.qkv_proj"))
        self.assertFalse(hit(ignore, "language_model.model.layers.2.self_attn.qkv_proj"))
        self.assertTrue(hit(groups["group_int8_g128"]["targets"], "language_model.model.layers.3.self_attn.output_gate_proj"))
        self.assertTrue(hit(groups["group_int4_g32"]["targets"], "language_model.model.layers.3.mlp.gate_up_proj"))
        self.assertTrue(hit(groups["group_int8_g128"]["targets"], "language_model.model.layers.0.mlp.down_proj"))
        self.assertNotIn("lm_head", ignore)
        unq = self.s.quantization_config(plan, "fp", "fp", self.root)
        self.assertIn("lm_head", unq["ignore"])
        self.assertIn("re:.*embed_tokens.*", unq["ignore"])


if __name__ == "__main__":
    unittest.main()


try:
    from compressed_tensors.compressors.pack_quantized import helpers as ct_helpers
except Exception:  # pragma: no cover - optional dependency
    ct_helpers = None


@unittest.skipIf(torch is None, "torch/safetensors not installed")
class MuseGlimmerStudyWidths(unittest.TestCase):
    """Widths other than 4 and 8 bits and the asymmetric grid (added for the Humming and zero-point kernels)."""

    @classmethod
    def setUpClass(cls):
        cls.s = load_module()

    def test_parse_scheme_widths_and_asymmetric(self):
        spec = self.s.parse_scheme("w6g128")
        self.assertEqual((spec["bits"], spec["group"], spec["asym"]), (6, 128, False))
        spec = self.s.parse_scheme("w4g32a")
        self.assertEqual((spec["bits"], spec["group"], spec["asym"]), (4, 32, True))
        self.assertTrue(self.s.plain_packing(self.s.parse_scheme("w8g32")))
        self.assertFalse(self.s.plain_packing(self.s.parse_scheme("w4g32a")))
        self.assertFalse(self.s.plain_packing(self.s.parse_scheme("w5g32")))
        for bad in ("w1g32", "w9", "w4g32b"):
            with self.assertRaises(ValueError):
                self.s.parse_scheme(bad)

    def test_rtn_any_symmetric_matches_packer_codes(self):
        torch.manual_seed(1)
        w = torch.randn(8, 64).to(torch.bfloat16)
        for bits in (4, 8):
            codes, scale, zero = self.s.rtn_any(w, bits, 32)
            ref_codes, ref_scale = self.s.q.rtn_codes(w, bits, 32)
            self.assertIsNone(zero)
            self.assertTrue(torch.equal(codes, ref_codes.to(torch.int8)))
            self.assertTrue(torch.equal(scale, ref_scale))

    def test_error_falls_with_width_and_with_zero_points(self):
        torch.manual_seed(2)
        w = (torch.randn(16, 256) * 0.05 + 0.02).to(torch.bfloat16)  # shifted: a symmetric grid wastes range
        err = lambda bits, asym: float((self.s.int_rtn(w, bits, 32, asym).float() - w.float()).pow(2).mean())
        widths = [err(b, False) for b in (3, 4, 5, 6, 7, 8)]
        self.assertEqual(widths, sorted(widths, reverse=True))
        self.assertLess(err(4, True), err(4, False))
        codes, scale, zero = self.s.rtn_any(w, 4, 32, True)
        self.assertTrue(int(codes.min()) >= -8 and int(codes.max()) <= 7)
        self.assertTrue(int(zero.min()) >= -8 and int(zero.max()) <= 7)
        # zero is exactly representable (the group range always contains it)
        z = self.s.int_rtn(torch.zeros(2, 64, dtype=torch.bfloat16), 4, 32, True)
        self.assertEqual(float(z.abs().max()), 0.0)

    @unittest.skipIf(ct_helpers is None, "compressed-tensors not installed")
    def test_pack_any_round_trip_and_dense_width(self):
        torch.manual_seed(3)
        w = torch.randn(12, 96).to(torch.bfloat16)
        for bits, asym in ((3, False), (5, False), (6, False), (7, False), (4, True), (8, False)):
            codes, scale, zero = self.s.rtn_any(w, bits, 32, asym)
            packed = self.s.pack_any(codes, scale, zero, bits)
            self.assertEqual(tuple(packed["weight_packed"].shape), (12, -(-96 * bits // 32)))
            self.assertEqual("weight_zero_point" in packed, asym)
            back = self.s.unpack_any({"p." + k: v for k, v in packed.items()}, "p.", bits, "cpu")
            self.assertTrue(torch.equal(back, self.s.dequant_any(codes, scale, zero)))

    def test_config_marks_asymmetric_groups(self):
        plan = [{leaf: "fp" for leaf in self.s.LEAVES} for _ in range(4)]
        plan[0]["gu"] = plan[0]["d"] = "w4g32a"
        plan[1]["gu"] = plan[1]["d"] = "w6g128"
        cfg = self.s.quantization_config(plan, "fp", "fp", Path("."))
        groups = cfg["config_groups"]
        self.assertFalse(groups["group_int4_g32_zp"]["weights"]["symmetric"])
        self.assertEqual(groups["group_int6_g128"]["weights"]["num_bits"], 6)
        self.assertTrue(groups["group_int6_g128"]["weights"]["symmetric"])

    def test_vision_quantization_targets_and_ignore(self):
        plan = [{leaf: "w8g128" for leaf in self.s.LEAVES} for _ in range(2)]
        cfg = self.s.quantization_config(plan, "w8g32", "w8g128", Path("."), vision="w8g128")
        targets = cfg["config_groups"]["group_int8_g128"]["targets"]
        hit = lambda patterns, name: any(re.compile(p[3:]).match(name) for p in patterns if p.startswith("re:"))
        for name in ("vision_encoder.transformer.7.attn.qkv_proj", "vision_encoder.transformer.7.mlp.c_fc",
                     "model.vision_tower.layers.7.attn.proj", "model.vision_tower.layers.7.mlp.fc2"):
            self.assertTrue(hit(targets, name), name)
            self.assertFalse(hit(cfg["ignore"], name), name)
        for name in ("vision_adapter.c_fc", "vision_projection", "vision_encoder.conv1_linear"):
            self.assertTrue(hit(cfg["ignore"], name), name)
        self.assertNotIn("re:.*vision.*", cfg["ignore"])
        self.assertIn("re:.*vision.*", self.s.quantization_config(plan, "fp", "fp", Path("."))["ignore"])
        keep = "model.vision_tower.layers.3.attn.q_proj.weight"
        self.assertTrue(self.s.VISION_LINEAR.match(keep))
        self.assertFalse(self.s.VISION_LINEAR.match("model.vision_tower.layers.3.attn.q_proj.bias"))
        self.assertFalse(self.s.VISION_LINEAR.match("model.vision_adapter.fc1.weight"))

    def test_official_int4_scheme_and_config(self):
        spec = self.s.parse_scheme("int4m")
        self.assertEqual((spec["kind"], spec["bits"], spec["group"], spec["offset_group"]), ("official", 4, 128, 256))
        plan = [{leaf: "int4m" for leaf in self.s.LEAVES} for _ in range(2)]
        plan[1]["gu"] = plan[1]["d"] = "w6g128"
        cfg = self.s.quantization_config(plan, "int4m", "w8g128", Path("."))
        groups = cfg["config_groups"]
        meta = groups["group_int4_g128_off256"]["weights"]
        self.assertEqual((meta["num_bits"], meta["group_size"], meta["symmetric"]), (4, 128, True))
        self.assertEqual(meta["observer_kwargs"], {"offset_group": 256})
        self.assertIn("re:.*embed_tokens$", groups["group_int4_g128_off256"]["targets"])
        self.assertEqual(groups["group_int6_g128"]["weights"]["observer_kwargs"], {})
        self.assertIn("re:.*lm_head$", groups["group_int8_g128"]["targets"])

    def test_official_vision_groups(self):
        plan = [{leaf: "int4m" for leaf in self.s.LEAVES} for _ in range(2)]
        cfg = self.s.quantization_config(plan, "int4m", "int4m", Path("."), vision="int4m")
        groups = cfg["config_groups"]
        hit = lambda label, name: any(re.compile(p[3:]).match(name) for p in groups[label]["targets"])
        self.assertTrue(hit("group_int8_g32_off32", "vision_encoder.transformer.3.attn.qkv_proj"))
        self.assertTrue(hit("group_int8_g32_off32", "model.vision_tower.layers.3.attn.v_proj"))
        self.assertTrue(hit("group_int4_g32_off32", "vision_encoder.transformer.3.attn.o_proj"))
        self.assertTrue(hit("group_int4_g32_off32", "model.vision_tower.layers.3.mlp.fc1"))
        self.assertFalse(hit("group_int4_g32_off32", "model.vision_tower.layers.3.attn.q_proj"))
        self.assertTrue(hit("group_int8_g32", "vision_encoder.transformer.3.mlp.c_proj"))
        self.assertEqual(groups["group_int8_g32"]["weights"]["observer_kwargs"], {})
        self.assertEqual(groups["group_int4_g32_off32"]["weights"]["observer_kwargs"], {"offset_group": 32})
        # decoder projections never match a vision group
        self.assertFalse(hit("group_int4_g32_off32", "language_model.model.layers.3.self_attn.o_proj"))
