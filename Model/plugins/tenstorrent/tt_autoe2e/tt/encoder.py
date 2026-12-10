# SPDX-License-Identifier: Apache-2.0
"""One AutoE2E BEV frame on the device: 6 x (t1 TSA -> LN -> rebatched 4-level SCA -> LN -> FFN -> LN), in the
schedule of ``reference/port_form.py`` (layer 0's TSA + LN is a constant).

Every tensor of the BEV stream is TILE ``[1, 1, 60000, 256]`` bf16 in DRAM. Per frame the host geometry
(``host/geometry.py``) is uploaded: ``sca_index``, ``base`` (Q16.16 anchors per level), ``seg`` (the kernel's camera
segments), ``gather`` (K scatter gathers), ``scale``, ``observed``. The FPN levels arrive as rows ``[1, 1, 6 h w, 256]``
(camera-major) bf16 TILE.

TSA (layers 1-5): upstream projects ``pin = [q | q + pos]``; with ``W = [Wa | Wb]`` that is ``(Wa + Wb) q`` plus
the per-layer constant ``Wb pos + b`` (``pos`` is fixed), so the device projects ``q`` alone (K = 256) and adds the
constant (fp32, the cell-centre base folded in for the positions): one fp32 sampling projection in the merged layout
of 16 head blocks (block ``2 head + queue``: 4 points x (x, y), scaled by 2^16) -> int32 positions; one fp32
attention projection to the compact logits (4 per block) for the kernel's own softmax; the value
projection as 8 maps 300 x 200 in L1 shared by the two blocks of a head (``hdiv`` 2); the queue mean (x 0.5) folded
into the output projection over the 16 merged blocks.

SCA: the query rows of every camera gathered by ``sca_index`` (``ttnn.embedding`` from the query + a zero row); fp32
sampling projection (2^16-scaled, upstream's column order head, level, point, xy) + ``base`` repeated over the heads
-> int32 positions; fp32 attention projection -> head split -> softmax over the 32 (level, point) columns of a head;
per level one kernel call (``loc_off`` 16 l, ``att_col0`` 8 l) on that level's 48 value maps (map ``head * 6 +
camera``, the runtime camera segments) and the 4 level outputs summed; the scatter over cameras as K gathers of the
stacked rows + a zero row, times ``scale``; output projection, residual + LN.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..host.geometry import R_CAP, CmGeometry, level_sizes, tsa_base, use_cm
from ..reference.port_form import BEV_H, BEV_W, E, HEADS, LEVELS, LN_EPS, Q
from ..ttaw.models.second import RowLinear
from .msda_cm import cm_anchors, fused_projection, msda_cm
from .msda_k import msda
from .msda_tsa import msda_tsa, tsa_fused_weights, upload_tsa_const

PREC = "HiFi4+fp32+l1acc:w=fp32"
SCALE = 65536.0


# bf16 weights for the value / output projections and the FFN (fp32 weights for the sampling offsets and attention
# logits): HiFi2 is exact for 8-bit bf16 x bf16 mantissas (-12.4 ms/step with T8 HiFi2, controls_rel_l2 0.52%, 5s 9.7 mm)
GROUP_PREC = {"VAL": "HiFi2+fp32+l1acc", "OUT": "HiFi2+fp32+l1acc", "FFN": "HiFi2+fp32+l1acc"}


def prec(group: str, default: Optional[str] = None) -> str:
    """Precision of a linear group (``AE_PREC_<GROUP>`` overrides, for experiments): OFF / ATT (sampling offsets and
    attention logits; fp32 weights), VAL (value projections), OUT (output projections), FFN (bf16 weights)."""
    import os

    return os.environ.get(f"AE_PREC_{group}", default or GROUP_PREC.get(group, PREC))


def _np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _free(*ts):
    import ttnn

    for t in ts:
        if t is not None:
            ttnn.deallocate(t)


class _LN:
    def __init__(self, norm):
        self.g = _np(norm.weight).reshape(1, -1)
        self.b = _np(norm.bias).reshape(1, -1)
        self.dev = None

    def __call__(self, x, residual=None, cfg=None, memory_config=None):
        import torch
        import ttnn

        d = x.device()
        if self.dev is None:
            def up(a):
                return ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                       device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG)

            self.dev = (up(self.g), up(self.b))
        kw = {} if residual is None else {"residual_input_tensor": residual}
        return ttnn.layer_norm(x, weight=self.dev[0], bias=self.dev[1], epsilon=LN_EPS, compute_kernel_config=cfg,
                               memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG, **kw)


_DTYPE_KW = {"ok": None}


def add_f32(a, b):
    """``a + b`` as float32 (bf16 inputs welcome): ``ttnn.add(..., dtype=float32)`` when this ttnn takes an output
    dtype (decided on the first, eager call), else typecasts + add."""
    import ttnn

    if _DTYPE_KW["ok"] is not False:
        try:
            out = ttnn.add(a, b, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _DTYPE_KW["ok"] = True
            return out
        except TypeError:
            _DTYPE_KW["ok"] = False
    fa = a if a.dtype == ttnn.float32 else ttnn.typecast(a, ttnn.float32)
    fb = b if b.dtype == ttnn.float32 else ttnn.typecast(b, ttnn.float32)
    out = ttnn.add(fa, fb, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if fa is not a:
        _free(fa)
    if fb is not b:
        _free(fb)
    return out


def linear_l1(lin, x):
    """``lin(x)`` (a RowLinear) with its output in L1 interleaved (the same ttnn.linear call otherwise)."""
    import ttnn

    if isinstance(lin, PcLinear):
        return lin(x, memory_config=ttnn.L1_MEMORY_CONFIG)
    from ..ttaw.tensors import ttnn_dtype

    weight, bias, grid, cfg = lin._device or lin._upload(x.device())
    return ttnn.linear(x, weight, bias=bias, activation=lin.activation, compute_kernel_config=cfg, core_grid=grid,
                       memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn_dtype(lin.output_dtype))


# Explicit matmul program configs per (K tiles, N tiles, fp32 out, relu), from the sweep of tests/dev_layer_ops.py on
# 60,000 BEV rows (1.2-1.8x faster than ttnn's choice for core_grid; the same fp32 accumulation, results within one
# rounding step), kept under an L1 budget for their circular buffers (L1 tensors such as the value maps live beside
# them): ("1d", in0_block_w, out_block_h, subblock h, subblock w) = in1 multicast, rows split over the grid;
# ("2d", grid x, in0_block_w, out_block_h, subblock h, subblock w)
_MM_SPECS = {
    (8, 16, True, False): ("2d", 8, 4, 4, 2, 2),     # sampling offsets 256 -> 512 (fp32)
    (8, 8, True, False): ("1d", 8, 4, 1, 4),         # attention / TSA packed proj 256 -> 256 (fp32)
    (8, 8, False, False): ("1d", 8, 4, 1, 4),        # output / value projections (1 K-step, zero partials)
    (8, 16, False, True): ("1d", 4, 2, 1, 4),        # FFN 1 (relu, 120-core 1D -> 256 us vs 426 us!)
    (8, 16, False, False): ("2d", 8, 4, 4, 2, 2),
    (16, 8, False, False): ("1d", 4, 2, 1, 4),       # FFN 2, TSA output (512 -> 256)
    (16, 8, True, False): ("1d", 4, 2, 1, 4),
    (8, 4, True, False): ("1d", 8, 4, 1, 4),         # TSA offsets 256 -> 128 (fp32)
    (8, 24, True, False): ("2d", 8, 4, 4, 1, 3),     # SCA offsets + logits 256 -> 768 (fp32)
}
_MM_BUDGET = {"dram": 800 << 10, "l1": 280 << 10}


def _mm_footprint(spec, k: int, n: int, fp32_out: bool) -> int:
    """Circular-buffer bytes of a spec (bf16 activations; bf16 weights when not fp32_out, fp32 weights when fp32_out)."""
    if spec[0] == "1d":
        _, ibw, obh, _, _ = spec
        pcn = n
    else:
        _, nx, ibw, obh, _, _ = spec
        pcn = n // nx
    wb = 4096 if fp32_out else 2048
    return (2 * obh * ibw * 2048 + 2 * ibw * pcn * wb + obh * pcn * (4096 if fp32_out else 2048)
            + (obh * pcn * 4096 if k // ibw > 1 else 0))


def mm_program_config(device, rows: int, k: int, n: int, fp32_out: bool, relu: bool, budget: str = "dram"):
    """The matmul program config of a ``[rows, 32 k] x [32 k, 32 n]`` linear (``None``: ttnn's own choice, as
    ``AE_MM_PC=0`` forces)."""
    import os

    import ttnn

    if os.environ.get("AE_MM_PC", "1") == "0":
        return None
    sbw0 = next(w for w in (4, 2, 1) if n % w == 0)
    spec: tuple[Any, ...] = _MM_SPECS.get((k, n, fp32_out, relu)) or (
        "1d", next(b for b in (4, 2, 1) if k % b == 0), 4, 1, sbw0)
    if budget == "l1":
        spec = ("1d", next(b for b in (2, 1) if k % b == 0), 2, 1, sbw0)
    while _mm_footprint(spec, k, n, fp32_out) > _MM_BUDGET[budget]:
        if spec[0] == "2d":
            spec = ("1d", min(int(spec[2]), 4), int(spec[3]), 1, sbw0)
        elif int(spec[2]) > 1:
            spec = (spec[0], int(spec[1]), int(spec[2]) // 2, 1, int(spec[4]))
        elif int(spec[1]) > 1:
            spec = (spec[0], int(spec[1]) // 2, int(spec[2]), int(spec[3]), int(spec[4]))
        else:
            return None
    g = device.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    mt = -(-int(rows) // 32)
    act = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None
    if spec[0] == "2d":
        _, nx, ibw, obh, sbh, sbw = (spec[0], int(spec[1]), int(spec[2]), int(spec[3]), int(spec[4]), int(spec[5]))
        pcm = -(-mt // gy)
        if pcm % obh or n % nx:
            return None
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(nx, gy), in0_block_w=ibw, out_subblock_h=sbh,
            out_subblock_w=sbw, out_block_h=obh, out_block_w=n // nx, per_core_M=pcm, per_core_N=n // nx,
            transpose_mcast=False, fused_activation=act)
    _, ibw, obh, sbh, sbw = (spec[0], int(spec[1]), int(spec[2]), int(spec[3]), int(spec[4]))
    pcm = -(-mt // (gx * gy))
    obh = min(obh, pcm)
    while pcm % obh:
        obh -= 1
    while obh % sbh:
        sbh -= 1
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=ibw, out_subblock_h=sbh,
        out_subblock_w=sbw, out_block_h=obh, out_block_w=n, per_core_M=pcm, per_core_N=n, fuse_batch=True,
        fused_activation=act, mcast_in0=False)


class PcLinear(RowLinear):
    """A RowLinear run with an explicit program config (:func:`mm_program_config`, cached per row count)."""

    def __call__(self, x: Any, memory_config: Any = None, *, budget: Optional[str] = None) -> Any:
        import ttnn

        from ..ttaw.tensors import ttnn_dtype

        if int(x.shape[-1]) != self.in_channels:
            raise ValueError(f"{self.name}: input has {int(x.shape[-1])} channels, expected {self.in_channels}")
        weight, bias, grid, cfg = self._device or self._upload(x.device())
        rows = 1
        for i in range(len(x.shape) - 1):
            rows *= int(x.shape[i])
        mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
        if budget is None:
            budget = "l1" if mc.buffer_type == ttnn.BufferType.L1 else "dram"
        cache = self.__dict__.setdefault("_pcs", {})
        if (rows, budget) not in cache:
            cache[(rows, budget)] = mm_program_config(x.device(), rows, self.in_channels // 32,
                                                      self.out_channels // 32, self.output_dtype == "float32",
                                                      self.activation == "relu", budget)
        pc = cache[(rows, budget)]
        if pc is None or self.in_channels % 32 or self.out_channels % 32:
            return ttnn.linear(x, weight, bias=bias, activation=self.activation, compute_kernel_config=cfg,
                               core_grid=grid, memory_config=mc, dtype=ttnn_dtype(self.output_dtype))
        return ttnn.linear(x, weight, bias=bias, program_config=pc, compute_kernel_config=cfg, memory_config=mc,
                           dtype=ttnn_dtype(self.output_dtype))


def _lin(w_out_in: np.ndarray, b: Optional[np.ndarray], *, out="bfloat16", act=None, name="linear",
         group: str = "OFF") -> PcLinear:
    """nn.Linear weight ``[out, in]`` -> PcLinear (``[in, out]``)."""
    return PcLinear(np.ascontiguousarray(w_out_in.T), b, activation=act, precision=prec(group), output_dtype=out,
                    name=name)


def cm_column_orders():
    """Column orders of the sampling offsets / attention logits for ``msda_cm``: its reader RISC h reads only its own
    points ``p = 4 h + q`` (one 32-column tile per head and RISC), and its compute kernel's SFPU finds level l's point q
    in lane ``s = (2 q + 7 (l & 1)) & 7`` of a face (the broadcast lanes 2 q after one rotation for odd levels):
    offsets ``j * 64 + h * 32 + 16 (l >> 1) + 2 s + xy`` (upstream ``j * 64 + l * 16 + 2 p + xy``), logits
    ``j * 32 + 16 h + 2 s + (l >> 1)`` (upstream ``j * 32 + l * 8 + p``; the softmax over a head's 32 columns does not
    depend on their order). Returns the two index arrays ``new -> upstream``."""
    po = np.zeros(HEADS * 64, np.int64)
    pa = np.zeros(HEADS * 32, np.int64)
    for j in range(HEADS):
        for h in range(2):
            for lv in range(LEVELS):
                for q in range(4):
                    p = 4 * h + q
                    s = (2 * q + 7 * (lv & 1)) & 7
                    for xy in range(2):
                        po[j * 64 + h * 32 + 16 * (lv >> 1) + 2 * s + xy] = j * 64 + lv * 16 + 2 * p + xy
                    pa[j * 32 + 16 * h + 2 * s + (lv >> 1)] = j * 32 + lv * 8 + p
    assert sorted(po) == list(range(HEADS * 64)) and sorted(pa) == list(range(HEADS * 32))
    return po, pa


def _permuted(lin: RowLinear, perm: np.ndarray) -> "PcLinear":
    """``lin`` with its output columns reordered (``out[:, n] = lin_out[:, perm[n]]``)."""
    return PcLinear(lin.weight_host[:, perm], lin.bias_host[perm], activation=lin.activation, precision=lin.precision,
                    output_dtype=lin.output_dtype, name=lin.name)


class _Layer:
    tsa_const_dev: Any
    tsa_off_dev: Any
    tsa_att_dev: Any
    sca_proj: PcLinear
    sca_wb: Any

    def __init__(self, layer, i: int, pos: np.ndarray):
        import os
        sa, ca, ffn = layer.self_attention, layer.cross_attention, layer.ffn
        self.i = i
        if i > 0:
            self.tsa_v = _lin(_np(sa.value_proj.weight), _np(sa.value_proj.bias), name=f"l{i}.tsa.value", group="VAL")
            tsa_fuse = os.environ.get("AE_TSA_FUSE", "1") != "0"
            if tsa_fuse:
                # Fused v3 path: 1-tile-per-head external [256, 256] packed proj + packed const_oa + [256, 256] out
                # AE_TSA_PROJ_BF16=1 (default): bf16 L1 proj (HiFi2 exact bf16xbf16 -> 150 us vs 520 us fp32 DRAM,
                # halves msda_tsa read traffic & moves it to L1; const_oa remains exact fp32).
                wt_oa, self.tsa_const = tsa_fused_weights(sa, pos)
                self.tsa_proj_bf16 = os.environ.get("AE_TSA_PROJ_BF16", "1") != "0"
                if self.tsa_proj_bf16:
                    self.tsa_oa = PcLinear(wt_oa, None, precision="HiFi2+fp32+l1acc", output_dtype="bfloat16",
                                           name=f"l{i}.tsa.oa")
                else:
                    self.tsa_oa = PcLinear(wt_oa, None, precision=prec("OFF"), output_dtype="float32",
                                           name=f"l{i}.tsa.oa")
                wo = _np(sa.output_proj.weight)   # [256, 256]
                self.tsa_out = _lin(wo, _np(sa.output_proj.bias), name=f"l{i}.tsa.out", group="OUT")
            else:
                # Legacy path: merged [512, 256] output projection with 0.5 mean folded in
                # pin = [q | q + pos] -> (Wa + Wb) q + (Wb pos + b): the second term is a per-layer constant
                p64 = pos.astype(np.float64)
                w, b = _np(sa.sampling_offsets.weight).astype(np.float64), _np(sa.sampling_offsets.bias).astype(np.float64)
                self.tsa_off = _lin(((w[:, :E] + w[:, E:]) * SCALE).astype(np.float32), None, out="float32",
                                    name=f"l{i}.tsa.off")
                self.tsa_off_c = ((p64 @ w[:, E:].T + b) * SCALE + tsa_base().astype(np.float64)).astype(np.float32)
                # [64, 512]: compact logits of the in-kernel softmax (4 per block)
                w, b = _np(sa.attention_weights.weight).astype(np.float64), _np(sa.attention_weights.bias).astype(np.float64)
                self.tsa_att = _lin((w[:, :E] + w[:, E:]).astype(np.float32), None, out="float32", name=f"l{i}.tsa.att",
                                    group="ATT")
                self.tsa_att_c = (p64 @ w[:, E:].T + b).astype(np.float32)
                wo = _np(sa.output_proj.weight)   # [256, 256] (out, in = head * 32 + d)
                wo2 = np.zeros((E, 16 * 32), np.float32)
                for h in range(HEADS):
                    for q in range(2):
                        wo2[:, (2 * h + q) * 32:(2 * h + q + 1) * 32] = 0.5 * wo[:, h * 32:(h + 1) * 32]
                self.tsa_out = _lin(wo2, _np(sa.output_proj.bias), name=f"l{i}.tsa.out", group="OUT")
        self.sca_v = _lin(_np(ca.value_proj.weight), _np(ca.value_proj.bias), name=f"l{i}.sca.value", group="VAL")
        self.sca_off = _lin(_np(ca.sampling_offsets.weight) * SCALE, _np(ca.sampling_offsets.bias) * SCALE,
                            out="float32", name=f"l{i}.sca.off")
        self.sca_att = _lin(_np(ca.attention_weights.weight), _np(ca.attention_weights.bias), out="float32",
                            name=f"l{i}.sca.att", group="ATT")
        self.sca_out = _lin(_np(ca.output_proj.weight), _np(ca.output_proj.bias), name=f"l{i}.sca.out", group="OUT")
        self.ffn1 = _lin(_np(ffn[0].weight), _np(ffn[0].bias), act="relu", name=f"l{i}.ffn1", group="FFN")
        self.ffn2 = _lin(_np(ffn[3].weight), _np(ffn[3].bias), name=f"l{i}.ffn2", group="FFN")
        self.norms = [_LN(n) for n in layer.norms]


class TtBevEncoder:
    """``TtBevEncoder(device, model)`` (``model`` the loaded upstream AutoE2E); ``frame(levels, geo)``."""

    def __init__(self, device: Any, model: Any, *, image: int = 512):
        import os
        import torch
        import ttnn

        from ..reference.port_form import PortForm

        self.device = device
        self.image = image
        self.sizes = level_sizes(image)
        pf = PortForm(model)
        vf = pf.vf
        pos = pf.position.numpy()
        self.layers = [_Layer(lay, i, pos) for i, lay in enumerate(vf.layers)]

        def up(a, dt=ttnn.bfloat16):
            return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a, np.float32)),
                                   dtype=dt, layout=ttnn.TILE_LAYOUT, device=device,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

        self.layer0 = up(pf.layer0.numpy().reshape(1, 1, Q, E))
        self.tsa_fuse = os.environ.get("AE_TSA_FUSE", "1") != "0"
        for L in self.layers[1:]:
            if self.tsa_fuse:
                # Fused v3 path: upload packed 1-tile-per-head const_oa (Wb @ pos + b + tsa_base)
                L.tsa_const_dev = upload_tsa_const(L.tsa_const, device)
                del L.tsa_const
            else:
                # Legacy path: upload the large constant DRAM tables
                L.tsa_off_dev = up(L.tsa_off_c.reshape(1, 1, Q, 128), ttnn.float32)
                L.tsa_att_dev = up(L.tsa_att_c.reshape(1, 1, Q, 64), ttnn.float32)
                del L.tsa_off_c, L.tsa_att_c
        # level + camera embeddings of the value input, per level [1, 1, 6 h w, 256] (camera-major rows)
        lvl, cam = pf.level_emb.numpy(), pf.camera_emb.numpy()
        self.emb = []
        for lv, (h, w) in enumerate(self.sizes):
            e = np.repeat((lvl[lv][None] + cam[:6])[:, None, :], h * w, axis=1).reshape(1, 1, 6 * h * w, E)
            self.emb.append(up(e))
        self.prof: Optional[Dict[str, float]] = None   # set to {} to time the blocks (synchronizes the device)
        self.pairs = True                               # pixel-pair value maps (2x faster SCA kernel, same values)

        # cross-attention value maps as quads (the 4 corners of a point in one 256-byte read; the same values)
        self.quads = self.pairs and os.environ.get("AE_QUADS", "1") != "0"
        # cell-major cross-attention (one kernel per layer, no gather / scatter / level sum); layer 0's query is the
        # constant LN0(TSA0(bev_queries)), so its sampling offsets and weights are constants too
        self.cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                                          packer_l1_acc=True)
        self.cfg_ln = self.cfg
        self.cm = self.quads and use_cm()
        # intermediates read once by the next linear kept in L1 interleaved (no DRAM round trip) where they fit beside
        # the value maps and the kernel buffers: the FFN hidden (AE_L1_FFN), the TSA kernel output (AE_L1_TSA)
        def l1(k: str, d: str):
            return ttnn.L1_MEMORY_CONFIG if os.environ.get(k, d) != "0" else ttnn.DRAM_MEMORY_CONFIG

        self._mid_ffn = l1("AE_L1_FFN", "1")
        self._l1_ffn_q = l1("AE_L1_FFN_Q", "0")
        self._l1_tsa_q = l1("AE_L1_TSA_Q", "0") if self.tsa_fuse else ttnn.DRAM_MEMORY_CONFIG
        tsa_proj_bf16 = self.tsa_fuse and os.environ.get("AE_TSA_PROJ_BF16", "1") != "0"
        self._mid_tsa = l1("AE_L1_TSA", "0" if (self._l1_tsa_q == ttnn.L1_MEMORY_CONFIG or tsa_proj_bf16) else ("1" if self.tsa_fuse else "0"))
        self._mid_sca = l1("AE_L1_SCA", "0")
        self._mid_res = l1("AE_L1_RES", "1")
        self._cm0: Optional[tuple[Any, Any]] = None
        self.cm0_pre = False
        if self.cm:
            po, pa = cm_column_orders()
            # the offsets and logits as ONE 256 -> 768 projection (the query read once; AE_SCA_MERGE=0: two)
            self.sca_merge = os.environ.get("AE_SCA_MERGE", "1") != "0"
            for L in self.layers:
                L.sca_off = _permuted(L.sca_off, po)
                L.sca_att = _permuted(L.sca_att, pa)
                if self.sca_merge:
                    L.sca_proj = PcLinear(np.concatenate([L.sca_off.weight_host, L.sca_att.weight_host], axis=1),
                                          np.concatenate([L.sca_off.bias_host, L.sca_att.bias_host]),
                                          precision=L.sca_off.precision, output_dtype="float32",
                                          name=f"l{L.i}.sca.proj")
            # the projection of layers 1.. inside the kernel (its compute kernel has room for it: the reader RISC-Vs
            # bound the kernel), AE_SCA_FUSE=0: a separate linear
            self.sca_fuse = self.sca_merge and os.environ.get("AE_SCA_FUSE", "1") != "0"
            if self.sca_fuse:
                for L in self.layers[1:]:
                    L.sca_wb = up(fused_projection(L.sca_proj.weight_host, L.sca_proj.bias_host, HEADS)
                                  .reshape(1, 1, 288, 96 * HEADS), ttnn.float32)
            L0 = self.layers[0]
            # Layer 0's query is constant: pre-convert offsets -> int32 and logits -> 32-col fp32 softmax once at init
            self.cm0_pre = os.environ.get("AE_CM0_PRE", "1") != "0"
            if self.cm0_pre:
                off0_f = L0.sca_off(self.layer0)                                      # [1, 1, Q, 512] fp32
                off0_i = ttnn.typecast(off0_f, ttnn.int32)                            # exact SFPU typecast
                _free(off0_f)
                att0_f = L0.sca_att(self.layer0)                                      # [1, 1, Q, 256] fp32
                lh0 = self._heads(att0_f, HEADS)                                      # [1, 8, Q, 32] fp32
                _free(att0_f)
                sm0_h = ttnn.softmax(lh0, dim=-1, compute_kernel_config=self.cfg)     # exact device fp32 softmax
                _free(lh0)
                sm0_np = ttnn.to_torch(sm0_h).float().numpy()[:, :, :Q, :].transpose(0, 2, 1, 3).reshape(
                    1, 1, Q, HEADS * 32)
                _free(sm0_h)
                self._cm0 = (off0_i, up(sm0_np, ttnn.float32))
            elif self.sca_merge:
                self._cm0 = (L0.sca_proj(self.layer0), None)
            else:
                self._cm0 = (L0.sca_off(self.layer0), L0.sca_att(self.layer0))

    # ------------------------------------------------------------------ inputs
    def upload_geometry(self, geo) -> Dict[str, Any]:
        """Host :class:`FrameGeometry` -> device tensors (fresh; a traced runner copies into persistent ones)."""
        import torch
        import ttnn

        d = self.device
        t = {}
        if isinstance(geo, CmGeometry):
            t["table"] = ttnn.from_torch(torch.from_numpy(geo.table.reshape(1, 1, Q, 32)), dtype=ttnn.int32,
                                         layout=ttnn.TILE_LAYOUT, device=d)
            t["observed"] = ttnn.from_torch(torch.from_numpy(geo.observed.reshape(1, 1, Q, 1)), dtype=ttnn.bfloat16,
                                            layout=ttnn.TILE_LAYOUT, device=d)
            return t
        t["sca_index"] = ttnn.from_torch(torch.from_numpy(geo.sca_index.astype(np.int64)).to(torch.int32),
                                         dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
        t["base"] = ttnn.from_torch(torch.from_numpy(geo.base.reshape(1, 1, geo.base.shape[0], -1)), dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, device=d)
        t["seg"] = ttnn.from_torch(torch.from_numpy(geo.seg.astype(np.int64)).to(torch.int32), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
        t["gather"] = [ttnn.from_torch(torch.from_numpy(geo.gather[k:k + 1].astype(np.int64)).to(torch.int32),
                                       dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
                       for k in range(geo.gather.shape[0])]
        t["scale"] = ttnn.from_torch(torch.from_numpy(geo.scale.reshape(1, 1, Q, 1)), dtype=ttnn.float32,
                                     layout=ttnn.TILE_LAYOUT, device=d)
        t["observed"] = ttnn.from_torch(torch.from_numpy(geo.observed.reshape(1, 1, Q, 1)), dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=d)
        t["nseg"] = len(geo.seg_rows)
        return t

    # ------------------------------------------------------------------ blocks
    def _t(self, name, t0):
        """Profiling: add the time since ``t0`` to block ``name`` (device synchronized); returns the new t0."""
        import time

        import ttnn

        if self.prof is None:
            return t0
        ttnn.synchronize_device(self.device)
        t = time.perf_counter()
        self.prof[name] = self.prof.get(name, 0.0) + (t - t0)
        return t

    def _heads(self, x, n, mc=None):
        import ttnn

        out, _, _ = ttnn.experimental.nlp_create_qkv_heads(x, num_heads=int(n), num_kv_heads=0,
                                                           transpose_k_heads=False,
                                                           memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
        return out

    def _maps(self, proj, n_maps, h, w, quad=False):
        """value projection ``[1, 1, S h w, 256]`` -> the ``msda`` value of the 8 S maps (map head * S + s): pixel-pair
        maps ``(8 S, h, w + 1, 64)`` in L1 (``tt/pairmap.py``; one 128-byte read per two corners) when ``self.pairs``,
        else stick maps ``(8 S, h, w, 32)`` in L1."""
        import ttnn

        if self.pairs:
            from .pairmap import pair_maps

            p1 = proj if proj.memory_config().buffer_type == ttnn.BufferType.L1 else \
                ttnn.to_memory_config(proj, ttnn.L1_MEMORY_CONFIG)
            out = pair_maps(p1, heads=HEADS, sub=int(n_maps) // HEADS, hw=(h, w), quad=quad)
            if p1 is not proj:
                _free(p1)
            return out
        heads = self._heads(proj, HEADS)
        rm = ttnn.to_layout(heads, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        _free(heads)
        return ttnn.reshape(rm, (int(n_maps), int(h), int(w), 32))

    def _tsa_fused(self, L: _Layer, query):
        """Fused TSA v3 using ``msda_tsa``: single [256, 256] packed proj (bf16 L1 by default) + packed fp32 const_oa +
        in-SFPU 4-way softmax + L1 pair maps + merged queues -> [1, 1, Q, 256] bf16 -> [256, 256] out."""
        import time
        import ttnn

        t0 = self._t('-', time.perf_counter())
        if L.tsa_proj_bf16:
            # Allocate vproj -> maps -> free vproj FIRST so bf16 proj (256 KiB) reuses vproj's top L1 slot (zero hole)
            vproj = L.tsa_v(query, memory_config=self._mid_res, budget="dram")  # [1, 1, Q, 256] bf16 L1
            maps = self._maps(vproj, HEADS, BEV_H, BEV_W, quad=False)           # (8, 300, 201, 64) bf16 L1
            _free(vproj)
            t0 = self._t('tsa.value_maps', t0)
            proj = L.tsa_oa(query, memory_config=ttnn.L1_MEMORY_CONFIG, budget="dram")  # [1, 1, Q, 256] bf16 L1
            t0 = self._t('tsa.proj_loc_att', t0)
        else:
            proj = L.tsa_oa(query, budget="dram")                               # [1, 1, Q, 256] fp32 DRAM
            t0 = self._t('tsa.proj_loc_att', t0)
            vproj = L.tsa_v(query, memory_config=self._mid_res, budget="dram")  # [1, 1, Q, 256] bf16 L1
            maps = self._maps(vproj, HEADS, BEV_H, BEV_W, quad=False)           # (8, 300, 201, 64) bf16 L1
            _free(vproj)
            t0 = self._t('tsa.value_maps', t0)
        out = msda_tsa(maps, proj, L.tsa_const_dev, nq=Q, memory_config=self._mid_tsa)  # [1, 1, Q, 256] bf16
        _free(maps, proj)
        t0 = self._t('tsa.msda', t0)
        y = L.tsa_out(out, memory_config=self._mid_res, budget="dram")          # [1, 1, Q, 256] bf16
        _free(out)
        self._t('tsa.out', t0)
        return y

    def _tsa(self, L: _Layer, query):
        import time

        import ttnn

        t0 = self._t('-', time.perf_counter())
        off = L.tsa_off(query)                                                  # [1, 1, Q, 128] fp32
        loc_f = ttnn.add(off, L.tsa_off_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)   # + Wb pos + b + base
        _free(off)
        loc = ttnn.typecast(loc_f, ttnn.int32)
        _free(loc_f)
        lg = L.tsa_att(query)                                                   # [1, 1, Q, 64] fp32
        logits = ttnn.add(lg, L.tsa_att_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _free(lg)
        t0 = self._t('tsa.proj_loc_att', t0)
        vproj = linear_l1(L.tsa_v, query) if self.pairs else L.tsa_v(query)
        maps = self._maps(vproj, HEADS, BEV_H, BEV_W)
        _free(vproj)
        t0 = self._t('tsa.value_maps', t0)
        out = msda(maps, loc, logits, points=4, nq=Q, sub=1, hdiv=2, loc_hs=8, softmax=True,
                   memory_config=self._mid_tsa)                                 # [1, 1, Q, 512]
        _free(maps, loc, logits)
        t0 = self._t('tsa.msda', t0)
        y = L.tsa_out(out, memory_config=self._mid_res, budget="dram")
        _free(out)
        self._t('tsa.out', t0)
        return y

    def _sca(self, L: _Layer, query, xs, g):
        import time

        import ttnn

        from ..ttaw.ops.gather import with_zero_rows

        t0 = self._t('-', time.perf_counter())
        table = with_zero_rows(query)                                           # [1, 1, Q + 1, 256] RM
        rows = ttnn.embedding(g["sca_index"], table, layout=ttnn.TILE_LAYOUT, padding_idx=Q,
                              embeddings_type=ttnn.EmbeddingsType.PADDED)
        _free(table)
        rows = ttnn.reshape(rows, (1, 1, R_CAP, E))
        t0 = self._t('sca.gather_rows', t0)
        # positions = fp32 offsets (Q16.16 units) + the anchors repeated over the heads, as int32 (msda's LOCF mode
        # adds the anchors in the kernel instead, but its per-point float -> int conversions on the reader RISC-Vs
        # cost more than this add + typecast: e16_base, SCA kernel 88 -> 131 ms per frame); the softmax over a
        # head's 4 levels x 8 points once per layer (in-kernel it would repeat in each of the 4 level calls: 2x slower)
        off = L.sca_off(rows)                                                   # [1, 1, R, 512] fp32
        loc_f = ttnn.add(off, g["base512"], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _free(off)
        loc = ttnn.typecast(loc_f, ttnn.int32)
        _free(loc_f)
        logits = L.sca_att(rows)                                                # [1, 1, R, 256] fp32
        _free(rows)
        lh = self._heads(logits, HEADS)
        _free(logits)
        att = ttnn.softmax(lh, dim=-1, compute_kernel_config=self.cfg)          # per head over (level, point)
        _free(lh)
        t0 = self._t('sca.proj_loc_att', t0)
        acc = None
        for lv, (h, w) in enumerate(self.sizes):
            vproj = linear_l1(L.sca_v, xs[lv]) if self.pairs else L.sca_v(xs[lv])
            maps = self._maps(vproj, HEADS * 6, h, w, quad=self.quads)
            _free(vproj)
            t0 = self._t('sca.value_maps', t0)
            o = msda(maps, loc, att, points=8, nq=R_CAP, segments=[0] * g["nseg"], seg_table=g["seg"],
                     loc_hs=64, loc_off=16 * lv, att_col0=8 * lv)
            _free(maps)
            t0 = self._t(f'sca.msda.l{lv}', t0)
            if acc is None:
                acc = o                                                         # bf16; the sums are fp32
            else:
                nxt = add_f32(acc, o)
                _free(acc, o)
                acc = nxt
        _free(loc, att)
        t0 = self._t('sca.level_sum', t0)
        stacked = ttnn.typecast(acc, ttnn.bfloat16)
        _free(acc)
        st = with_zero_rows(stacked)                                            # [1, 1, R + 1, 256] RM
        _free(stacked)
        tot = None
        for gi in g["gather"]:
            part = ttnn.embedding(gi, st, layout=ttnn.TILE_LAYOUT, padding_idx=R_CAP,
                                  embeddings_type=ttnn.EmbeddingsType.PADDED)
            part = ttnn.reshape(part, (1, 1, Q, E))
            if tot is None:
                tot = part
            else:
                nxt = add_f32(tot, part)
                _free(tot, part)
                tot = nxt
        _free(st)
        assert tot is not None
        if tot.dtype != ttnn.float32:                                           # K = 1: no sum
            t32 = ttnn.typecast(tot, ttnn.float32)
            _free(tot)
            tot = t32
        att_mean = ttnn.multiply(tot, g["scale"], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _free(tot)
        attended = ttnn.typecast(att_mean, ttnn.bfloat16)
        _free(att_mean)
        t0 = self._t('sca.scatter', t0)
        y = L.sca_out(attended)
        _free(attended)
        self._t('sca.out', t0)
        return y

    def _sca_cm(self, L: _Layer, query, xs, g):
        """The cell-major cross-attention (``msda_cm``): offsets / weights on the Q cells, the 4 levels' quad maps, one
        kernel; ``g["table"]`` the frame's cell table."""
        import time

        import ttnn

        t0 = self._t('-', time.perf_counter())
        const = L.i == 0 and self._cm0 is not None
        fused = not const and getattr(L, "sca_wb", None) is not None
        if const and self._cm0 is not None:
            loc, att = self._cm0
        elif fused:
            loc, att = query, None                                              # projected in the kernel
        else:
            # raw fp32 projections: msda_cm makes the offsets int32 and runs the softmax per head in the kernel
            if self.sca_merge:
                loc, att = L.sca_proj(query), None                              # [1, 1, Q, 768] fp32
            else:
                loc = L.sca_off(query)                                          # [1, 1, Q, 512] fp32
                att = L.sca_att(query)                                          # [1, 1, Q, 256] fp32
        t0 = self._t('sca.proj_loc_att', t0)
        maps = []
        for lv, (h, w) in enumerate(self.sizes):
            vproj = L.sca_v(xs[lv], memory_config=ttnn.L1_MEMORY_CONFIG, budget="dram")
            maps.append(self._maps(vproj, HEADS * 6, h, w, quad=True))
            _free(vproj)
        t0 = self._t('sca.value_maps', t0)
        o = msda_cm(maps, loc, att, g["table"], memory_config=self._mid_sca, proj=L.sca_wb if fused else None,
                    anchors=g.get("anchors"), preconv=const and self.cm0_pre)
        _free(*maps)
        if not const and not fused:
            _free(loc, att)
        t0 = self._t('sca.msda', t0)
        y = L.sca_out(o, memory_config=self._mid_res, budget="dram")
        _free(o)
        self._t('sca.out', t0)
        return y

    def frame(self, levels: Sequence[Any], g: Dict[str, Any], *, trace: Optional[List] = None):
        """``levels``: 4 x ``[1, 1, 6 h w, 256]`` bf16 TILE FPN rows; ``g`` from :meth:`upload_geometry` -> the BEV
        ``[1, 1, Q, 256]`` bf16 (zero where no camera sees the cell)."""
        import ttnn

        cm = "table" in g
        own_obs = cm and "observed" not in g
        own_anchors = cm and "anchors" not in g
        if own_anchors and own_obs:
            # emit both anchor terms and observed mask in one cm_anchors pass (eliminates 8 x 3 slice+typecast+gtz ops)
            anc, obs = cm_anchors(g["table"], with_obs=True)
            g = dict(g, anchors=anc, observed=obs)
        else:
            if own_obs:
                cnt = ttnn.typecast(ttnn.slice(g["table"], [0, 0, 0, 18], [1, 1, Q, 19]), ttnn.bfloat16)
                g = dict(g, observed=ttnn.gtz(cnt))
                _free(cnt)
            if own_anchors:
                g = dict(g, anchors=cm_anchors(g["table"]))
        own_base = not cm and "base512" not in g
        if own_base:
            g["base512"] = ttnn.repeat(g["base"], ttnn.Shape([1, 1, 1, HEADS]), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        xs = [ttnn.add(levels[lv], self.emb[lv], memory_config=ttnn.DRAM_MEMORY_CONFIG) for lv in range(LEVELS)]
        query = self.layer0
        own = False
        for L in self.layers:
            if L.i > 0:
                y = self._tsa_fused(L, query) if self.tsa_fuse else self._tsa(L, query)
                q2 = L.norms[0](y, residual=query, cfg=self.cfg_ln)
                _free(y)
                if own:
                    _free(query)
                query, own = q2, True
            y = self._sca_cm(L, query, xs, g) if cm else self._sca(L, query, xs, g)
            q2 = L.norms[1](y, residual=query, cfg=self.cfg_ln, memory_config=self._l1_ffn_q)
            _free(y)
            if own:
                _free(query)
            query, own = q2, True
            import time

            t0 = self._t('-', time.perf_counter())
            h1 = L.ffn1(query, memory_config=self._mid_ffn, budget="dram")
            y = L.ffn2(h1, memory_config=self._mid_res, budget="dram")
            _free(h1)
            ln2_mc = self._l1_tsa_q if L.i + 1 < len(self.layers) else ttnn.DRAM_MEMORY_CONFIG
            q2 = L.norms[2](y, residual=query, cfg=self.cfg_ln, memory_config=ln2_mc)
            _free(y)
            self._t('ffn_ln', t0)
            _free(query)
            query = q2
            if trace is not None:
                trace.append(ttnn.to_torch(query).float().numpy().reshape(Q, E))
        _free(*xs)
        if own_base:
            _free(g.pop("base512"))
        out = ttnn.multiply(query, g["observed"], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _free(query)
        if own_obs:
            _free(g["observed"])
        if own_anchors:
            _free(g["anchors"])
        return out
