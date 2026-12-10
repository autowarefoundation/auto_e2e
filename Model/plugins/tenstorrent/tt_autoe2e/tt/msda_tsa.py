# SPDX-License-Identifier: Apache-2.0
"""``msda_tsa``: fused t1 temporal self-attention kernel for AutoE2E's BEV encoder (v3).

Uses one external ``[Q, 256] -> [Q, 256]`` fp32 linear (``tsa_oa``) that packs both queue entries'
sampling offsets ``(x, y)`` AND attention logits into ONE 32-column tile per head:
  - Face 0/2 (Queue 0, cols 0..15):  ``x_q`` at ``4q``, ``y_q`` at ``4q+1``,
    ``lg_q`` at ``(14, 2, 6, 10)`` (SFPU lanes ``7, 1, 3, 5`` -> one ``subvec_shflror1`` aligns
    all 4 logits onto lanes ``0, 2, 4, 6`` with ``x_q, y_q``).
  - Face 1/3 (Queue 1, cols 16..31): same layout shifted by +16 cols.

Inside the kernel:
  - PART 0 (NCRISC) reads 1 fp32 tile per item from ``proj`` and PART 1 (BRISC) reads 1 fp32 tile
    per item from precomputed ``const_oa`` (``Wb @ pos + b + tsa_base`` in the exact same packed
    1-tile-per-head layout), both overlapped with L1 pair-map gathers under one barrier (zero CPU
    scatter overhead; only 276 KiB CBs/core).
  - Compute adds ``proj + const_oa`` in exact fp32, emits int32 offsets to readers, runs in-SFPU
    4-element softmax + bilinear weights, tilizes L1 pair maps, and accumulates all 32 (point,
    corner) products directly in fp32 ``DEST[0]`` via Blackhole ELWMUL accumulation (1 DEST
    acquire, 1 bf16 pack directly to ``cb_out``).
"""
from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

__all__ = ["LG_COLS", "tsa_fused_weights", "upload_tsa_const", "msda_tsa"]

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TB16, TB32 = 2048, 4096
LG_COLS = (14, 2, 6, 10)   # 2 * ((2*q + 7) & 7) -> SFPU even-col lanes (7, 1, 3, 5)
OOB_OFF_F = -1.0e6


def tsa_fused_weights(sa: Any, pos: np.ndarray, *,
                      E: int = 256, BEV_H: int = 300, BEV_W: int = 200,
                      HEADS: int = 8, TSA_POINTS: int = 4,
                      SCALE: float = 65536.0) -> tuple[np.ndarray, np.ndarray]:
    """Prepare ``(wt, const_oa)`` float32 host arrays for :func:`msda_tsa` v3.

    - ``wt`` ``[E, HEADS * 32]`` (``[256, 256]``) fp32 (weight of external ``tsa_oa`` linear):
      for head ``j``, its single 32-column tile ``[32*j : 32*j+32]`` holds:
        * Queue 0 (``half=0``, cols ``0..15``):  ``x_q`` at ``4q``, ``y_q`` at ``4q+1``,
          ``lg_q`` at ``LG_COLS[q] = (14, 2, 6, 10)``.
        * Queue 1 (``half=1``, cols ``16..31``): same + 16.
    - ``const_oa`` ``[NB * 32, HEADS * 32]`` fp32 (uploaded TILE):
      exact ``Wb @ pos + b + tsa_base`` in the same 1-tile-per-head layout; padding rows
      ``[BEV_H*BEV_W, NB*32)`` carry ``-1e6`` in ``(x, y)`` columns so padding rows produce 0.
    """
    def _np64(t):
        return t.detach().float().cpu().numpy().astype(np.float64)

    Q = BEV_H * BEV_W
    NB = -(-Q // 32)
    w_off = _np64(sa.sampling_offsets.weight)     # [128, 512]
    b_off = _np64(sa.sampling_offsets.bias)       # [128]
    w_att = _np64(sa.attention_weights.weight)    # [64, 512]
    b_att = _np64(sa.attention_weights.bias)      # [64]

    w_off_q = (w_off[:, :E] + w_off[:, E:]) * SCALE   # [128, 256]
    w_att_q = (w_att[:, :E] + w_att[:, E:])           # [64, 256]

    pos64 = pos.astype(np.float64)                     # [Q, 256]
    off_c = (pos64 @ w_off[:, E:].T + b_off) * SCALE   # [Q, 128]
    att_c = pos64 @ w_att[:, E:].T + b_att             # [Q, 64]

    rr, cc = np.divmod(np.arange(Q, dtype=np.float64), BEV_W)
    x_base = cc * SCALE
    y_base = rr * SCALE

    wt = np.zeros((E, HEADS * 32), np.float32)
    const_oa = np.zeros((NB * 32, HEADS * 32), np.float32)

    for j in range(HEADS):
        base_col = j * 32
        for half in range(2):
            for q in range(TSA_POINTS):
                p = half * TSA_POINTS + q
                kx = j * 16 + 2 * p
                ky = j * 16 + 2 * p + 1
                ka = j * 8 + p
                oc = base_col + half * 16 + 4 * q
                lc = base_col + half * 16 + LG_COLS[q]
                wt[:, oc]     = w_off_q[kx].astype(np.float32)
                wt[:, oc + 1] = w_off_q[ky].astype(np.float32)
                wt[:, lc]     = w_att_q[ka].astype(np.float32)

                const_oa[:Q, oc]     = (off_c[:, kx] + x_base).astype(np.float32)
                const_oa[:Q, oc + 1] = (off_c[:, ky] + y_base).astype(np.float32)
                const_oa[:Q, lc]     = att_c[:, ka].astype(np.float32)
                if NB * 32 > Q:
                    const_oa[Q:, oc]     = OOB_OFF_F
                    const_oa[Q:, oc + 1] = OOB_OFF_F

    return wt, const_oa


def upload_tsa_const(const_oa: np.ndarray, device: Any) -> Any:
    """Upload packed ``const_oa`` ``[NB*32, H*32]`` fp32 TILE tensor to device DRAM."""
    import torch
    import ttnn

    return ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(const_oa, np.float32))[None, None],
        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG)


def msda_tsa(maps: Any, proj: Any, const_dev: Any, *,
             nq: int, memory_config: Any = None, fidelity: Optional[str] = None) -> Any:
    """Fused t1 TSA kernel on L1 pair value maps ``(H, HV, WV+1, 64)`` bf16 ROW_MAJOR,
    pre-projected ``proj`` ``[1, 1, nq, H*32]`` fp32 TILE, and ``const_dev`` ``[1, 1, NB*32, H*32]`` fp32 TILE.

    Returns ``[1, 1, nq, H*32]`` bf16 TILE.
    """
    import ttnn

    if maps.layout != ttnn.ROW_MAJOR_LAYOUT or maps.dtype != ttnn.bfloat16:
        raise ValueError("msda_tsa: maps must be bf16 ROW_MAJOR (pair format)")
    if maps.memory_config().buffer_type != ttnn.BufferType.L1:
        raise ValueError("msda_tsa: pair maps must be in L1")
    n_maps, hv, wv1, d = (int(maps.shape[i]) for i in range(4))
    if d != 64:
        raise ValueError(f"msda_tsa: pair maps last dim must be 64, got {d}")
    H = n_maps
    HV = hv
    WV = wv1 - 1

    nb = -(-int(nq) // 32)
    if proj.layout != ttnn.TILE_LAYOUT or proj.dtype not in (ttnn.float32, ttnn.bfloat16) or int(proj.shape[-1]) != H * 32:
        raise ValueError(f"msda_tsa: proj must be fp32/bf16 TILE [..., {H*32}], got {tuple(proj.shape)} {proj.dtype}")
    proj_bf16 = (proj.dtype == ttnn.bfloat16)
    if const_dev.layout != ttnn.TILE_LAYOUT or const_dev.dtype != ttnn.float32 or tuple(const_dev.shape)[-2:] != (nb * 32, H * 32):
        raise ValueError(f"msda_tsa: const_dev must be fp32 TILE [{nb*32}, {H*32}], got {tuple(const_dev.shape)}")

    dev = maps.device()
    nwork = nb * H

    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nc = gx * gy
    if nc % H != 0:
        raise ValueError(f"msda_tsa: core count {nc} must be a multiple of H={H}")

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, int(nq), H * 32]),
        ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
        memory_config or ttnn.DRAM_MEMORY_CONFIG)

    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    NS = 16
    ylut_pg = -(-(HV * 4) // TB16)

    def cb(idx, pages, dtype, size):
        return ttnn.CBDescriptor(
            total_size=pages * size, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)])

    cbs = [
        cb(0,  2 * NS,      ttnn.bfloat16, TB16),     # cb_in0
        cb(1,  2 * NS,      ttnn.bfloat16, TB16),     # cb_in1
        cb(2,  2,           ttnn.int32,    TB32),     # cb_pos_i
        cb(3,  2,           ttnn.float32,  TB32),     # cb_pos_f
        cb(4,  2,           ttnn.bfloat16 if proj_bf16 else ttnn.float32, TB16 if proj_bf16 else TB32),  # cb_proj
        cb(5,  8,           ttnn.float32,  TB32),     # cb_w
        cb(7,  2,           ttnn.float32,  TB32),     # cb_const (fed by PART 1)
        cb(16, 2,           ttnn.bfloat16, TB16),     # cb_out
        cb(17, 2,           ttnn.int32,    TB32),     # cb_off0
        cb(18, 2,           ttnn.int32,    TB32),     # cb_off1
        cb(19, NS,          ttnn.bfloat16, TB16),     # cb_tl0
        cb(20, NS,          ttnn.bfloat16, TB16),     # cb_tl1
        cb(21, 2 * ylut_pg, ttnn.bfloat16, TB16),     # cb_ylut (PART 0/1 scratch LUT)
    ]

    def acc(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    accs = acc(proj) + acc(const_dev) + acc(out)
    base = [nb, H, nc, gx, HV, WV, int(nq)]
    rd_ct = [0] + base + [0] + accs   # PART=0, WRITES_OUT=0 (feeds cb_proj)
    wr_ct = [1] + base + [1] + accs   # PART=1, WRITES_OUT=1 (feeds cb_const + writes out)
    cp_ct = [nwork, nc, gx, HV, WV]

    common = [maps.buffer_address(), proj.buffer_address(), const_dev.buffer_address(), out.buffer_address()]

    um = [ttnn.UnpackToDestMode.Default] * 64
    for i in (2, 3, 7) + (() if proj_bf16 else (4,)):
        um[i] = ttnn.UnpackToDestMode.UnpackToDestFp32

    fid = getattr(ttnn.MathFidelity, fidelity or os.environ.get("AE_TSA_FIDELITY", os.environ.get("AE_MSDA_FIDELITY", "HiFi4")))
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
    ccfg.unpack_to_dest_mode = um

    SRC = ttnn.KernelDescriptor.SourceType.FILE_PATH

    defines = [(f"MSDA_TSA_{d.upper()}", "1")
               for d in os.environ.get("AE_TSA_DEBUG", "").split(",") if d]
    if proj_bf16:
        defines.append(("MSDA_TSA_PROJ_BF16", "1"))

    def kd(name, ct, common_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, name), source_type=SRC, core_ranges=crs,
            compile_time_args=ct, defines=list(defines), runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=common_args, config=config)

    ks = [
        kd("msda_tsa_reader.cpp",  rd_ct, common, ttnn.ReaderConfigDescriptor()),
        kd("msda_tsa_reader.cpp",  wr_ct, common, ttnn.WriterConfigDescriptor()),
        kd("msda_tsa_compute.cpp", cp_ct, [],     ccfg),
    ]
    ttnn.generic_op([maps, proj, const_dev, out],
                    ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out
