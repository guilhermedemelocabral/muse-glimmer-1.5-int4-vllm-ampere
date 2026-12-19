"""Conversion of the vendor's packed INT4 tensors to the kernel layout (scripts/muse_glimmer_int4.py)."""

from __future__ import annotations

import importlib.util
import sys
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
    spec = importlib.util.spec_from_file_location("muse_glimmer_int4", SCRIPTS / "muse_glimmer_int4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["muse_glimmer_int4"] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "torch/safetensors not installed")
class MuseGlimmerInt4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_module()
        torch.manual_seed(0)
        n, k, g = 6, 512, 256
        cls.codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        cls.packed = (cls.codes[:, 0::2] | (cls.codes[:, 1::2] << 4)).contiguous()
        cls.scale = (torch.rand(n, k // g) * 0.01 + 0.001).half()
        cls.offset = (-7.5 + torch.randn(n, k // g)).half()

    def test_official_formula_unpacks_low_nibble_first(self):
        w = self.m.official_dequant(self.packed, self.scale, self.offset, dtype=torch.float32)
        ref = (self.codes.float().view(6, 2, 256) + self.offset.float()[..., None]) * self.scale.float()[..., None]
        self.assertTrue(torch.equal(w, ref.view(6, 512)))

    def test_kernel_layout_is_the_same_weight(self):
        t = self.m.to_kernel_layout(self.packed, self.scale, self.offset, scale_dtype=torch.float32)
        self.assertEqual(tuple(t["weight_packed"].shape), (6, 512 // 8))
        self.assertEqual(t["weight_packed"].dtype, torch.int32)
        self.assertEqual(tuple(t["weight_scale"].shape), (6, 512 // self.m.KERNEL_GROUP))
        self.assertEqual(tuple(t["weight_offset_corr"].shape), (6, 2))
        ref = self.m.official_dequant(self.packed, self.scale, self.offset, dtype=torch.float32)
        got = self.m.kernel_dequant(t, torch.float32)
        self.assertLess(float((got - ref).abs().max() / ref.abs().max()), 1e-6)

    def test_packed_bytes_match_compressed_tensors_packing(self):
        try:
            from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
        except Exception:  # pragma: no cover - optional dependency
            self.skipTest("compressed-tensors not installed")
        t = self.m.to_kernel_layout(self.packed, self.scale, self.offset)
        signed = (self.codes.to(torch.int16) - 8).to(torch.int8)
        self.assertTrue(torch.equal(t["weight_packed"], pack_to_int32(signed, 4, packed_dim=1)))

    def test_product_equals_kernel_part_plus_group_sum_correction(self):
        t = self.m.to_kernel_layout(self.packed, self.scale, self.offset, scale_dtype=torch.float32)
        x = torch.randn(3, 512)
        ref = x @ self.m.official_dequant(self.packed, self.scale, self.offset, dtype=torch.float32).T
        signed = self.codes.float() - 8.0
        sym = (signed.view(6, 4, 128) * t["weight_scale"][..., None]).view(6, 512)
        got = x @ sym.T + x.view(3, 2, 256).sum(-1) @ t["weight_offset_corr"].T
        self.assertLess(float((got - ref).abs().max()), 1e-4)

    def test_vision_layouts_reproduce_the_vendor_formulas(self):
        torch.manual_seed(1)
        n, k, g = 4, 64, 32
        codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
        scale = (torch.rand(n, k // g) * 0.01 + 0.001).half()
        low = (-torch.rand(n, k // g) * 0.08).half()
        ref = (codes.float().view(n, k // g, g) * scale.float()[..., None] + low.float()[..., None]).view(n, k)
        for bits in (4, 8):
            t = self.m.vision_affine_layout(packed, scale, low, bits)
            t["weight_scale"] = scale.float()  # the kernel rounds scales to its own dtype; check the algebra exactly
            self.assertLess(float((self.m.vision_dequant(t, bits) - ref).abs().max()), 1e-6)
        c8 = torch.randint(-127, 128, (n, k), dtype=torch.int8)
        t = self.m.vision_int8_layout(c8, scale, with_corr=True)
        t["weight_scale"] = scale.float()
        ref8 = (c8.float().view(n, k // g, g) * scale.float()[..., None]).view(n, k)
        self.assertLess(float((self.m.vision_dequant(t, 8) - ref8).abs().max()), 1e-6)
        self.assertEqual(float(t["weight_offset_corr"].abs().max()), 0.0)
