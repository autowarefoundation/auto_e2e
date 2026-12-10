# SPDX-License-Identifier: Apache-2.0
"""T8 temporal fusion on the device (upstream ``view_fusion/bevformer_v2_t8.py``): the 8 BEVs (oldest first,
current last) concatenated on channels (2048), 3 BasicBlocks of 512 channels at 300 x 200 (block 0's projection a
3 x 3 conv + BN), then Linear 512 -> 256 and LayerNorm per cell. BatchNorm folded; the 3 x 3 convs run DRAM-sliced.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..reference.port_form import BEV_H, BEV_W, LN_EPS, Q
from ..ttaw.ops.conv import Conv2d, FeatureMap, residual_add
from .encoder import _lin
from .image import _arr, fold_bn

T8 = "Reactive_E2E.FeatureFusion.temporal_fusion"
PREC = "HiFi2+fp32+l1acc"     # exact 8x8 bf16 mantissa product: -10 ms/step vs HiFi3, lower controls_rel_l2 (0.76% vs 2.05%)


class TtT8:
    def __init__(self, state: Dict[str, Any], *, precision: str = PREC):
        import os

        import ttnn

        precision = os.environ.get("AE_PREC_T8", precision)
        # block-sharded DRAM slices with double-buffered activations and weights (tests/dev_t8_sweep.py: 3 x 3 512
        # 8.44 -> 7.36 ms, the fused 2048 -> 1024 34.6 -> 30.1 ms, the same outputs bit for bit); AE_T8_DBUF=0: ttnn's
        # default config
        cc = None
        if os.environ.get("AE_T8_DBUF", "1") != "0":
            cc = dict(shard_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED, enable_act_double_buffer=True,
                      enable_weights_double_buffer=True)
        # block 0's conv1 (relu) and its 3 x 3 projection read the same 2048-channel input: one conv to 1024 channels
        # (the two weight sets stacked), then the halves (AE_T8_FUSE=0: two convs)
        self.fuse0 = os.environ.get("AE_T8_FUSE", "1") != "0"
        self.fused0 = None
        self.blocks = []
        for b in range(3):
            p = f"{T8}.layers.{b}"
            c1 = Conv2d(*fold_bn(state, p + ".conv1", p + ".bn1"), padding=1, activation="relu", precision=precision,
                        conv_config=cc, name=f"t8.{b}.conv1")
            c2 = Conv2d(*fold_bn(state, p + ".conv2", p + ".bn2"), padding=1, precision=precision,
                        conv_config=cc, name=f"t8.{b}.conv2")
            ds = None
            if p + ".downsample.0.weight" in state:
                ds = Conv2d(*fold_bn(state, p + ".downsample.0", p + ".downsample.1"), padding=1, precision=precision,
                            conv_config=cc, name=f"t8.{b}.downsample")
            self.blocks.append((c1, c2, ds))
            if b == 0 and ds is not None and self.fuse0:
                w1, b1 = fold_bn(state, p + ".conv1", p + ".bn1")
                wd, bd = fold_bn(state, p + ".downsample.0", p + ".downsample.1")
                self.fused0 = Conv2d(np.concatenate([w1, wd]), np.concatenate([b1, bd]), padding=1,
                                     precision=precision, conv_config=cc, name="t8.0.conv1_downsample")
        self.linear = _lin(_arr(state[f"{T8}.layer_norm.0.weight"]), _arr(state[f"{T8}.layer_norm.0.bias"]),
                           name="t8.linear", group="OUT")
        self.ln_g = _arr(state[f"{T8}.layer_norm.1.weight"]).reshape(1, -1)
        self.ln_b = _arr(state[f"{T8}.layer_norm.1.bias"]).reshape(1, -1)
        self._ln: Optional[Tuple[Any, Any]] = None

    def __call__(self, bevs: Sequence[Any]) -> Any:
        """``bevs``: 8 x ``[1, 1, Q, 256]`` bf16 TILE (oldest first) -> ``[1, 1, Q, 256]`` bf16 TILE."""
        import torch
        import ttnn

        d = bevs[0].device()
        x = FeatureMap(ttnn.concat(list(bevs), dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG), 1, BEV_H, BEV_W, 2048)
        for bi, (c1, c2, ds) in enumerate(self.blocks):
            if bi == 0 and self.fused0 is not None:
                f = self.fused0(x)
                ft = f.tensor
                rows = int(ft.shape[-2])
                h = f.with_tensor(ttnn.relu(ttnn.slice(ft, [0, 0, 0, 0], [1, 1, rows, 512])), 512)
                idt = f.with_tensor(ttnn.slice(ft, [0, 0, 0, 512], [1, 1, rows, 1024]), 512)
                f.deallocate()
                o = c2(h)
                h.deallocate()
            else:
                h = c1(x)
                o = c2(h)
                h.deallocate()
                idt = ds(x) if ds is not None else x
            y = residual_add(o, idt, "relu")
            o.deallocate()
            if ds is not None:
                idt.deallocate()
            x.deallocate()
            x = y
        t = ttnn.reshape(x.tensor, (1, 1, Q, 512)) if tuple(x.tensor.shape) != (1, 1, Q, 512) else x.tensor
        z = self.linear(t)
        x.deallocate()
        if self._ln is None:
            def up(a):
                return ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d)

            self._ln = (up(self.ln_g), up(self.ln_b))
        cfg = ttnn.init_device_compute_kernel_config(d.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                     math_approx_mode=False, fp32_dest_acc_en=True)
        out = ttnn.layer_norm(z, weight=self._ln[0], bias=self._ln[1], epsilon=LN_EPS, compute_kernel_config=cfg)
        ttnn.deallocate(z)
        return out
