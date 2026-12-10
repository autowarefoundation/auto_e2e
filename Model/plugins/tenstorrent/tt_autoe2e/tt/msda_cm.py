# SPDX-License-Identifier: Apache-2.0
"""``msda_cm``: the AutoE2E spatial cross-attention of one layer as ONE kernel, cell-major (kernels
``msda_cm_{reader,compute}.cpp``; derived from ``msda_k``):

    out[q, j * 32 + d] = 1 / n_q * sum_{k < n_q} sum_l sum_p softmax_j(logits)[q, l, p]
                         * bilinear(value_l[j * 6 + cam_k(q)], anchor_{k, l, p % 4}(q) + off[q, j, l, p])[d]

with ``n_q`` the number of cameras that see cell ``q`` (at most 2), zero padding outside the maps. Unlike the rebatched
form (``msda`` on per-camera row lists + the scatter over cameras + a sum over the levels) the rows are the cells:
the offsets / weights are computed once per cell (upstream gathers the same query for every camera), there is no
gather, no scatter and no level sum, and everything is summed in fp32 with one bf16 rounding at the end.

- ``maps``: 4 quad maps ``(8 * 6, h_l + 1, w_l + 1, 128)`` bf16 ROW_MAJOR in L1 (``tt/pairmap.py`` ``quad=True``);
- ``off``: fp32 TILE ``[1, 1, Q, 512]`` (the 2^16-scaled sampling projection), column
  ``j * 64 + h * 32 + l * 8 + 2 q + (x, y)`` = the offset of point ``p = 4 h + q`` (``tt/encoder.py``
  ``cm_column_orders``: reader RISC h hands one tile per item to the compute kernel, which makes it int32 Q16.16);
- ``logits``: fp32 TILE ``[1, 1, Q, 256]`` (the attention projection), column ``j * 32 + 16 h + 4 l + q`` = the logit
  of point ``4 h + q``; the softmax over a head's 32 columns runs in the kernel. ``None``: ``off`` is ONE merged
  ``[1, 1, Q, 768]`` projection, the offsets in columns ``[0, 512)`` and the logits in ``[512, 768)``;
- ``table``: int32 TILE ``[1, 1, Q, 32]`` (``host.geometry.cm_table``): per slot k the 4 anchors as
  ``round(uv * 2^(16 + smax))`` in columns ``8 k + 2 a + (x, y)``, the cameras in 16 + k (-1: none), the count in 18;
- ``proj`` (fused form): fp32 TILE ``[1, 1, 288, 96 H]`` = ``[W; bias x 32]`` with head j's 96 columns at ``96 j``
  (:func:`fused_projection`); then ``off`` is the layer's query (bf16 TILE ``[1, 1, Q, 256]``) and the kernel's
  compute runs the projection per item (no separate linear, no fp32 projection in DRAM).

Output ``[1, 1, Q, 256]`` bf16 TILE.
"""
from __future__ import annotations

import os
from typing import Any, Optional, Sequence

__all__ = ["msda_cm", "fused_projection", "cm_anchors"]

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TB16, TB32, QPAGE = 2048, 4096, 256


def fused_projection(weight, bias, heads: int):
    """The fused form's ``proj`` operand (host numpy): ``weight`` ``[256, 96 H]`` / ``bias`` ``[96 H]`` of the merged
    projection (offsets in ``[0, 64 H)`` with head j's 64 at ``64 j``, logits in ``[64 H, 96 H)`` with head j's 32 at
    ``64 H + 32 j``) -> ``[288, 96 H]`` fp32: head j's offsets / logits at ``96 j`` / ``96 j + 64``, the bias on rows
    256 .. 287."""
    import numpy as np

    w = np.asarray(weight, np.float32)
    b = np.asarray(bias, np.float32)
    cols = np.concatenate([np.r_[64 * j:64 * j + 64, 64 * heads + 32 * j:64 * heads + 32 * j + 32]
                           for j in range(heads)])
    return np.concatenate([w[:, cols], np.tile(b[cols][None], (32, 1))], 0)


def cm_anchors(table: Any, *, with_obs: bool = False) -> Any:
    """The frame's per-cell terms for :func:`msda_cm` (kernel ``cm_anchors.cpp``, once per frame): ``table`` int32 TILE
    ``[1, 1, Q, 32]`` -> int32 TILE ``[1, 1, Q, 96]`` (and, with ``with_obs=True``, bf16 TILE ``[1, 1, Q, 1]`` observed
    mask where count > 0), per block the anchor terms ``(anchor_{k, a} >> l) - 2^15`` of slot 0 / 1 in the offsets'
    column layout (``-2^30`` where the slot is empty) and the fp32 factor 1 / (camera count) of the softmax weights."""
    import ttnn

    nq = int(table.shape[-2])
    dev = table.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nq, 96]), ttnn.int32, ttnn.TILE_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    obs = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nq, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG) if with_obs else out
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    pages = 5 if with_obs else 4
    cbs = [ttnn.CBDescriptor(total_size=pages * TB32, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=TB32)])]
    ct = [-(-nq // 32), gx * gy, gx, 0, nq, int(with_obs)] \
        + list(ttnn.TensorAccessorArgs(table).get_compile_time_args()) \
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()) \
        + list(ttnn.TensorAccessorArgs(obs).get_compile_time_args())
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "cm_anchors.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                              compile_time_args=ct, defines=[], runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[table.buffer_address(), out.buffer_address(), obs.buffer_address()],
                              config=ttnn.ReaderConfigDescriptor())
    io = [table, out, obs] if with_obs else [table, out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    return (out, obs) if with_obs else out


def msda_cm(maps: Sequence[Any], off: Any, logits: Optional[Any], table: Any, *, ncam: int = 6, slots: int = 2,
            memory_config: Any = None, debug: Sequence[str] = (), proj: Any = None, anchors: Any = None,
            preconv: bool = False, skip0: Optional[bool] = None) -> Any:
    """``anchors``: the frame's :func:`cm_anchors` of ``table`` (made here when absent).
    ``preconv``: ``off`` is already int32 Q16.16 ``[1, 1, Q, 64 H]`` and ``logits`` is already the 32-col fp32 softmax
    ``[1, 1, Q, 32 H]`` (skips typecast + softmax in compute).
    ``skip0``: early-skip blocks with ``nslot == 0`` before raw reads / convert_item (default: env ``AE_CM_SKIP0``, 0)."""
    import ttnn

    if len(maps) != 4:
        raise ValueError("msda_cm: 4 levels")
    fused = proj is not None
    merged = logits is None
    if preconv and fused:
        raise ValueError("msda_cm: preconv and proj (fused) are mutually exclusive")
    if preconv and merged:
        raise ValueError("msda_cm: preconv requires separate int32 off and fp32 softmax logits")
    use_skip0 = (os.environ.get("AE_CM_SKIP0", "0") != "0") if skip0 is None else bool(skip0)
    if fused:
        heads = int(proj.shape[-1]) // 96
        if off.dtype != ttnn.bfloat16 or int(off.shape[-1]) != 256 or int(proj.shape[-2]) != 288 or \
                proj.dtype != ttnn.float32:
            raise ValueError(f"msda_cm: fused form takes the bf16 query [1, 1, Q, 256] and the fp32 [288, 96 H] "
                             f"projection, got {tuple(off.shape)} {off.dtype} / {tuple(proj.shape)} {proj.dtype}")
        logits = proj
    elif merged:
        logits = off
        heads = int(off.shape[-1]) // 96
    else:
        assert logits is not None
        heads = int(logits.shape[-1]) // 32
    assert logits is not None
    nq = int(off.shape[-2])
    hv, wv = [], []
    for m in maps:
        n, h1, w1, d = (int(m.shape[i]) for i in range(4))
        if d != 128 or n != heads * ncam or m.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"msda_cm: quad maps ({heads * ncam}, h + 1, w + 1, 128), got {tuple(m.shape)}")
        hv.append(h1 - 1)
        wv.append(w1 - 1)
    if preconv:
        if off.dtype != ttnn.int32 or int(off.shape[-1]) != heads * 64:
            raise ValueError(f"msda_cm: preconv off int32 [1, 1, Q, {heads * 64}], got {off.dtype} {tuple(off.shape)}")
        if logits.dtype != ttnn.float32 or int(logits.shape[-2]) != nq or int(logits.shape[-1]) != heads * 32:
            raise ValueError(f"msda_cm: preconv logits fp32 [1, 1, Q, {heads * 32}], got {logits.dtype} "
                             f"{tuple(logits.shape)}")
    elif not fused:
        if off.dtype != ttnn.float32 or int(off.shape[-1]) != heads * (96 if merged else 64):
            raise ValueError(f"msda_cm: off fp32 [1, 1, Q, {heads * (96 if merged else 64)}], got {off.dtype} "
                             f"{tuple(off.shape)}")
        if logits.dtype != ttnn.float32 or int(logits.shape[-2]) != nq:
            raise ValueError(f"msda_cm: logits fp32 [1, 1, Q, H * 32], got {logits.dtype} {tuple(logits.shape)}")
    if table.dtype != ttnn.int32 or int(table.shape[-1]) != 32 or int(table.shape[-2]) != nq:
        raise ValueError(f"msda_cm: table int32 [1, 1, Q, 32], got {table.dtype} {tuple(table.shape)}")
    dev = off.device()
    own_anchors = anchors is None
    if own_anchors:
        anchors = cm_anchors(table)
    assert anchors is not None
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nq, heads * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nb = -(-nq // 32)
    nwork = nb * heads
    nc = gx * gy
    if fused and nc % heads:
        raise ValueError(f"msda_cm: the fused form needs the core count ({nc}) to be a multiple of the heads")
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    ns = 16

    # Phase AE-4a reader & compute optimizations:
    # - pin_l3: copy head j0's entire L3 quad map into local L1 once at startup (eliminates remote L3 NOC contention)
    # - fast_lut: precompute (row_y << 8) | bank_y LUT for L0..L2 (eliminates per-point udivsi3_const_divisor<120>)
    # - bf16_w: pack corner weights cb_w as bf16 (half pack/unpack bandwidth; exact 8x8 bf16xbf16 in HiFi2!)
    l3_pages = int(ncam) * (hv[3] + 1) * (wv[3] + 1)
    ylut_entries = int(ncam) * ((hv[0] + 1) + (hv[1] + 1) + (hv[2] + 1))
    pin_l3 = (nc % heads == 0 and os.environ.get("AE_CM_PINL3", "1") != "0"
              and l3_pages * QPAGE <= 130 * 1024)
    fast_lut = (nc % heads == 0 and os.environ.get("AE_CM_FASTLUT", "1") != "0"
                and ylut_entries * 4 <= 4096)
    bf16_w = os.environ.get("AE_CM_BF16W", "1") != "0"

    def cb(idx, pages, dtype, size):
        return ttnn.CBDescriptor(total_size=pages * size, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)])

    t_pages = 3 if use_skip0 else 2
    # cb(5): 9 bf16 tiles (8 weights + 1 guard tile for +528B shifted unpack) when bf16_w, else 8 fp32 tiles
    # cb(2, 3): cb_pos0/1 declared float32 (raw 32-bit pass-through with UnpackToDestFp32) to match cb_sm format
    # and eliminate per-half unpacker reconfig stalls in Step 1!
    cb_w_desc = cb(5, 9, ttnn.bfloat16, TB16) if bf16_w else cb(5, 8, ttnn.float32, TB32)
    pos_dt = ttnn.float32 if os.environ.get("AE_CM_POS_F32", "1") != "0" else ttnn.int32
    cbs = [cb(0, 2 * ns, ttnn.bfloat16, TB16), cb(1, 2 * ns, ttnn.bfloat16, TB16),
           cb(2, 4, pos_dt, TB32), cb(3, 4, pos_dt, TB32),
           cb_w_desc, cb(6, 1, ttnn.float32, TB32),
           cb(7, t_pages, ttnn.int32, TB32), cb(8, t_pages, ttnn.int32, TB32), cb(9, 2, ttnn.float32, TB32),
           cb(27, 9, ttnn.int32, TB32),
           cb(12, 3, ttnn.float32, TB32),
           cb(21, 4, ttnn.int32, TB32),
           cb(22, 4, ttnn.int32, TB32), cb(23, 2, ttnn.float32, TB32),
           cb(16, 2, ttnn.bfloat16, TB16), cb(19, ns, ttnn.bfloat16, TB16), cb(20, ns, ttnn.bfloat16, TB16)]
    if use_skip0:
        cbs.append(cb(24, 1, ttnn.bfloat16, TB16))
    if fused:
        cbs += [cb(4, 24, ttnn.bfloat16, TB16), cb(25, 24, ttnn.float32, TB32), cb(26, 3, ttnn.float32, TB32)]
    else:
        raw_dt = ttnn.int32 if preconv else ttnn.float32
        cbs += [cb(17, 3, raw_dt, TB32), cb(18, 3, raw_dt, TB32)]
    if pin_l3:
        cbs.append(cb(28, 1, ttnn.bfloat16, l3_pages * QPAGE))
    if fast_lut:
        cbs.append(cb(29, 1, ttnn.uint32, 4096))

    def acc(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    accs = acc(table) + acc(off) + acc(logits) + acc(out) + acc(anchors)
    tail = [nb, nq, heads, nc, gx]
    lv = [int(ncam), int(slots)] + hv + wv
    if fused:
        lv += [8, 0, 3 * heads, 0]
    elif merged:
        lv += [3 * heads, 0, 3 * heads, 2 * heads]
    else:
        lv += [2 * heads, 0, heads, 0]
    rd_ct = [0, 0, 2, 7, 4, 16, 9] + tail + [0, 1] + lv + accs
    wr_ct = [1, 1, 3, 8, 4, 16, 9] + tail + [1, 0] + lv + accs
    cp_ct = [nwork, nc, gx] + hv + wv
    common = [table.buffer_address(), off.buffer_address(), logits.buffer_address(), out.buffer_address()] + \
        [m.buffer_address() for m in maps] + [anchors.buffer_address()]
    um = [ttnn.UnpackToDestMode.Default] * 64
    for i in (2, 3, 6, 12, 23, 27) + ((26,) if fused else (17, 18)):
        um[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    fid = getattr(ttnn.MathFidelity, os.environ.get("AE_MSDA_FIDELITY", "HiFi3"))
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
    ccfg.unpack_to_dest_mode = um
    dbg = list(debug) + [d for d in os.environ.get("AE_MSDA_DEBUG", "").split(",") if d]
    # When bf16_w is enabled, bf16 x bf16 ELWMUL is bit-exact at HiFi2!
    mul_fid = os.environ.get("AE_CM_MUL_FID", "HiFi2" if bf16_w else "")
    defines = ([(f"MSDA_K_{d.upper()}", "1") for d in dbg]
               + ([("MSDA_CM_FUSED", "1")] if fused else [])
               + ([("MSDA_CM_PRECONV", "1")] if preconv else [])
               + ([("MSDA_CM_SKIP0", "1")] if use_skip0 else [])
               + ([("MSDA_CM_PINL3", "1")] if pin_l3 else [])
               + ([("MSDA_CM_FASTLUT", "1")] if fast_lut else [])
               + ([("MSDA_CM_BF16W", "1")] if bf16_w else [])
               + ([("MSDA_CM_POS_F32", "1")] if pos_dt == ttnn.float32 else [])
               + ([("MSDA_CM_MUL_FID", f"MathFidelity::{mul_fid}")] if mul_fid else []))
    SRC = ttnn.KernelDescriptor.SourceType.FILE_PATH

    def kd(name, ct, common_args, config):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, name), source_type=SRC, core_ranges=crs,
                                     compile_time_args=ct, defines=list(defines), runtime_args=ttnn.RuntimeArgs(),
                                     common_runtime_args=common_args, config=config)

    ks = [kd("msda_cm_reader.cpp", rd_ct, common, ttnn.ReaderConfigDescriptor()),
          kd("msda_cm_reader.cpp", wr_ct, common, ttnn.WriterConfigDescriptor()),
          kd("msda_cm_compute.cpp", cp_ct, [], ccfg)]
    ttnn.generic_op([table, off, logits] + list(maps) + [anchors, out],
                    ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    if own_anchors:
        ttnn.deallocate(anchors)
    return out
