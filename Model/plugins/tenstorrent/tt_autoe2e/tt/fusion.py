# SPDX-License-Identifier: Apache-2.0
"""Device modules after the encoder frames:

- :class:`TtFrontFusion`: ``fuse_front_camera`` (``bevformer_v2_t1.py``): the 1024 px front FPN through the
  content-only cross-attention (value / output projections without bias, no embeddings), the gated residual
  ``tanh(gate) * (LN(q + att) - LN(q))`` with the final layer's post-SCA norm, zero where the front camera sees
  nothing. Same rebatched 4-level kernel path as the encoder SCA, one camera segment.
- :class:`TtMapFusion`: ``MapDeformableCrossAttentionFusion``: per cell 8 points shared by the 8 heads, pixel
  offsets from ``LN(q)``, ``padding_mode="border", align_corners=True`` sampling of the navigation BEV = the position
  clamped to the map then zero-padded bilinear (``align_corners=False`` pixel convention with the reference at the
  cell itself); ``q + out_proj(att)``, then ``q + FFN(LN(q))`` with an exact GELU.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from ..host.geometry import level_sizes
from ..reference.port_form import BEV_H, BEV_W, E, HEADS, Q
from .encoder import SCALE, _free, _lin, _LN, _np, _permuted, cm_column_orders, linear_l1
from .image import _arr
from .msda_cm import cm_anchors, fused_projection, msda_cm
from .msda_k import PAD_LOGIT, msda
from .pairmap import pair_maps

MAP = "Reactive_E2E.MapBEVFusion"


class TtFrontFusion:
    def __init__(self, device: Any, tree: Any):
        import torch
        import ttnn

        vf = tree.Reactive_E2E.FeatureFusion.view_fusion
        att = vf.front_cross_attention
        self.device = device
        self.sizes = level_sizes(1024)
        self.v = _lin(_np(att.value_proj.weight), None, name="front.value", group="VAL")
        self.off = _lin(_np(att.sampling_offsets.weight) * SCALE, _np(att.sampling_offsets.bias) * SCALE,
                        out="float32", name="front.off")
        self.att = _lin(_np(att.attention_weights.weight), _np(att.attention_weights.bias), out="float32",
                        name="front.att", group="ATT")
        self.out = _lin(_np(att.output_proj.weight), None, out="float32", name="front.out", group="OUT")
        self.norm = _LN(vf.layers[-1].norms[1])
        gate = np.tanh(_np(vf.front_residual_gate).astype(np.float64)).astype(np.float32).reshape(1, 1, 1, E)
        self.gate = ttnn.from_torch(torch.from_numpy(gate), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        # the cell-major form (host.geometry.front_geometry: one camera slot): the projection inside msda_cm
        po, pa = cm_column_orders()
        off, att_ = _permuted(self.off, po), _permuted(self.att, pa)
        wb = fused_projection(np.concatenate([off.weight_host, att_.weight_host], axis=1),
                              np.concatenate([off.bias_host, att_.bias_host]), HEADS)
        self.wb = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(wb.reshape(1, 1, 288, 96 * HEADS))),
                                  dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                                          packer_l1_acc=True)

    def __call__(self, bev, levels: Sequence[Any], g: Dict[str, Any]):
        """``bev`` ``[1, 1, Q, 256]`` bf16; ``levels`` 4 x ``[1, 1, h w, 256]`` (the 1024 px front FPN); ``g`` the
        uploaded front geometry (``frame_geometry(P_front, 1024, r_cap=FRONT_CAP, k_cams=1)``)."""
        import ttnn

        from ..ttaw.ops.gather import with_zero_rows

        if "table" in g:
            return self._cm(bev, levels, g)
        cap = int(g["base"].shape[2])
        table = with_zero_rows(bev)
        rows = ttnn.embedding(g["sca_index"], table, layout=ttnn.TILE_LAYOUT, padding_idx=Q,
                              embeddings_type=ttnn.EmbeddingsType.PADDED)
        _free(table)
        rows = ttnn.reshape(rows, (1, 1, cap, E))
        base512 = ttnn.repeat(g["base"], ttnn.Shape([1, 1, 1, HEADS]), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        off = self.off(rows)                                                    # fp32, Q16.16 units
        loc_f = ttnn.add(off, base512)
        _free(off, base512)
        loc = ttnn.typecast(loc_f, ttnn.int32)
        _free(loc_f)
        logits = self.att(rows)
        _free(rows)
        lh, _, _ = ttnn.experimental.nlp_create_qkv_heads(logits, num_heads=HEADS, num_kv_heads=0,
                                                          transpose_k_heads=False,
                                                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _free(logits)
        att = ttnn.softmax(lh, dim=-1, compute_kernel_config=self.cfg)
        _free(lh)
        acc = None
        for lv, (h, w) in enumerate(self.sizes):
            vp = self.v(levels[lv])
            v1 = ttnn.to_memory_config(vp, ttnn.L1_MEMORY_CONFIG)
            _free(vp)
            maps = pair_maps(v1, heads=HEADS, sub=1, hw=(h, w))
            _free(v1)
            o = msda(maps, loc, att, points=8, nq=cap, segments=[0], seg_table=g["seg"], loc_hs=64,
                     loc_off=16 * lv, att_col0=8 * lv)
            _free(maps)
            of = ttnn.typecast(o, ttnn.float32)
            _free(o)
            if acc is None:
                acc = of
            else:
                nxt = ttnn.add(acc, of)
                _free(acc, of)
                acc = nxt
        _free(loc, att)
        st = with_zero_rows(ttnn.typecast(acc, ttnn.bfloat16))
        _free(acc)
        part = ttnn.embedding(g["gather"][0], st, layout=ttnn.TILE_LAYOUT, padding_idx=cap,
                              embeddings_type=ttnn.EmbeddingsType.PADDED)
        _free(st)
        part = ttnn.reshape(part, (1, 1, Q, E))
        return self._gate(bev, part, g["observed"])

    def _cm(self, bev, levels: Sequence[Any], g: Dict[str, Any]):
        """The cell-major form: the BEV cells as rows (no gather / scatter), the front camera's 4 levels as quad maps,
        offsets / weights projected in the kernel; zero on cells the front camera does not see."""

        table = g["table"]
        anchors, observed = cm_anchors(table, with_obs=True)
        maps = []
        for lv, (h, w) in enumerate(self.sizes):
            v1 = linear_l1(self.v, levels[lv])
            maps.append(pair_maps(v1, heads=HEADS, sub=1, hw=(h, w), quad=True))
            _free(v1)
        part = msda_cm(maps, bev, None, table, ncam=1, slots=1, proj=self.wb, anchors=anchors, skip0=True)
        _free(*maps)
        _free(anchors)
        out = self._gate(bev, part, observed)
        _free(observed)
        return out

    def _gate(self, bev, part, observed):
        """``tanh(gate) * (LN(q + out(part)) - LN(q))`` on the cells the front camera sees, added to ``bev``."""
        import ttnn

        delta = self.out(part)                                                  # fp32, no bias (count <= 1)
        _free(part)
        q32 = ttnn.typecast(bev, ttnn.float32)
        s = ttnn.add(q32, delta)
        _free(delta)
        a = self.norm(s, cfg=self.cfg)
        _free(s)
        b = self.norm(q32, cfg=self.cfg)
        res = ttnn.subtract(a, b)
        _free(a, b)
        obs32 = ttnn.typecast(observed, ttnn.float32)
        r1 = ttnn.multiply(res, obs32)
        _free(res, obs32)
        r2 = ttnn.multiply(r1, self.gate)
        _free(r1)
        out = ttnn.add(q32, r2)
        _free(r2, q32)
        o16 = ttnn.typecast(out, ttnn.bfloat16)
        _free(out)
        return o16


class TtMapFusion:
    def __init__(self, device: Any, state: Dict[str, Any]):
        import torch
        import ttnn

        self.device = device
        w = _arr(state[f"{MAP}.offset_proj.weight"])                            # [16, 256]: (point, xy)
        b = _arr(state[f"{MAP}.offset_proj.bias"])
        wp = np.zeros((32, E), np.float32)
        bp = np.zeros(32, np.float32)
        wp[:16], bp[:16] = w * SCALE, b * SCALE
        self.off = _lin(wp, bp, out="float32", name="map.off")
        w = _arr(state[f"{MAP}.attn_proj.weight"])                              # [64, 256]: (head, point)
        b = _arr(state[f"{MAP}.attn_proj.bias"])
        wa = np.zeros((HEADS * 32, E), np.float32)
        ba = np.full(HEADS * 32, PAD_LOGIT, np.float32)
        for h in range(HEADS):
            wa[h * 32:h * 32 + 8] = w[h * 8:(h + 1) * 8]
            ba[h * 32:h * 32 + 8] = b[h * 8:(h + 1) * 8]
        self.att = _lin(wa, ba, out="float32", name="map.att", group="ATT")
        self.out = _lin(_arr(state[f"{MAP}.out_proj.weight"]), _arr(state[f"{MAP}.out_proj.bias"]), name="map.out",
                        group="OUT")
        self.ffn1 = _lin(_arr(state[f"{MAP}.ffn.0.weight"]), _arr(state[f"{MAP}.ffn.0.bias"]), name="map.ffn1",
                         group="FFN")
        self.ffn2 = _lin(_arr(state[f"{MAP}.ffn.3.weight"]), _arr(state[f"{MAP}.ffn.3.bias"]), name="map.ffn2",
                         group="FFN")

        class _N:
            def __init__(s, k):
                s.weight, s.bias = state[f"{MAP}.{k}.weight"], state[f"{MAP}.{k}.bias"]

        self.norm_q = _LN(_N("norm_query"))
        self.norm_f = _LN(_N("norm_ffn"))
        r, c = np.divmod(np.arange(Q), BEV_W)
        base = np.full((Q, 32), -float(1 << 27), np.float32)
        base[:, 0:16:2] = (c[:, None] * SCALE).astype(np.float32)
        base[:, 1:16:2] = (r[:, None] * SCALE).astype(np.float32)
        lo = np.full((1, 1, 1, 32), -float(1 << 27), np.float32)
        hi = np.full((1, 1, 1, 32), -float(1 << 27), np.float32)
        lo[..., :16] = 0.0
        hi[..., 0:16:2] = (BEV_W - 1) * SCALE
        hi[..., 1:16:2] = (BEV_H - 1) * SCALE
        def up(a):
            return ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

        self.base = up(base.reshape(1, 1, Q, 32))
        self.lo, self.hi = up(lo), up(hi)
        self.cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                                          packer_l1_acc=True)

    def __call__(self, image_bev, nav_bev):
        """``image_bev``, ``nav_bev`` ``[1, 1, Q, 256]`` bf16 -> the fused BEV ``[1, 1, Q, 256]`` bf16."""
        import ttnn

        qn = self.norm_q(image_bev, cfg=self.cfg)
        off = self.off(qn)                                                      # [Q, 32] fp32 (16 real)
        loc = ttnn.add(off, self.base)
        _free(off)
        loc2 = ttnn.minimum(ttnn.maximum(loc, self.lo), self.hi)               # border: clamp to the map
        _free(loc)
        loc8 = ttnn.repeat(loc2, ttnn.Shape([1, 1, 1, HEADS]))
        _free(loc2)
        loci = ttnn.typecast(loc8, ttnn.int32)
        _free(loc8)
        logits = self.att(qn)
        _free(qn)
        lh, _, _ = ttnn.experimental.nlp_create_qkv_heads(logits, num_heads=HEADS, num_kv_heads=0,
                                                          transpose_k_heads=False,
                                                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _free(logits)
        att = ttnn.softmax(lh, dim=-1, compute_kernel_config=self.cfg)
        _free(lh)
        n1 = ttnn.to_memory_config(nav_bev, ttnn.L1_MEMORY_CONFIG)
        maps = pair_maps(n1, heads=HEADS, sub=1, hw=(BEV_H, BEV_W))
        _free(n1)
        o = msda(maps, loci, att, points=8, nq=Q, sub=1, loc_hs=32)
        _free(maps, loci, att)
        y = self.out(o)
        _free(o)
        q = ttnn.add(image_bev, y)
        _free(y)
        f = self.norm_f(q, cfg=self.cfg)
        h = self.ffn1(f)
        _free(f)
        h2 = ttnn.gelu(h, fast_and_approximate_mode=False)
        _free(h)
        y = self.ffn2(h2)
        _free(h2)
        out = ttnn.add(q, y)
        _free(q, y)
        return out
