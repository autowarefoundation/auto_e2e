# SPDX-License-Identifier: Apache-2.0
"""``msda``: the fixed-point multi-scale deformable attention kernel as one ``ttnn.generic_op``, vendored from the
BEVFormer-small p150 port (``tt_bevformer/tt/msda_k.py``, kernels ``msda_k_{reader,compute}.cpp``) and extended
for AutoE2E (see the reader's header):

    out[q, j * 32 + d] = sum_p attn[j, q, ATT_COL0 + p] * bilinear(value[map(j, q)], loc[j, q, p])[d]   (zero pad)

- ``value`` ``(N, h, w, 32)`` bf16 ROW_MAJOR in **L1** (one 64-byte stick per pixel); ``map(j, q) = (j // hdiv) *
  S + s(q)`` with ``S`` segments per head: ``segments`` = the row count of each segment (multiples of 32; the
  per-camera row lists of the rebatched cross-attention), or ``sub`` equal segments; with ``seg_table`` (a uint32
  ROW_MAJOR ``[1, 1, 1, 16]`` DRAM tensor holding the cumulative block ends) the kernel reads the segment ends at
  start, so a captured trace follows per-frame segments (``segments`` then only gives their number);
- ``loc`` int32 TILE: either the head split ``[1, H, Q, 32]`` (columns ``2p, 2p + 1`` = ``round(pixel * 2^16)``)
  or, with ``loc_hs``, the merged ``[1, 1, Q, W]`` map with head j's columns at ``j * loc_hs + loc_off`` (pixel =
  ``(g + 1) size / 2 - 0.5``, ``align_corners=False``);
- ``attn`` fp32 TILE ``[1, H, Q, 32]``: the weight of point p in column ``att_col0 + p``.

Output ``[1, 1, Q, H * 32]`` bf16 TILE (merged heads). Compute: the four corner weights in fp32 on the SFPU, the
products accumulated in fp32 by the packer, one bf16 rounding at the end (the BEVFormer port's numerics).
"""
from __future__ import annotations

import os
import struct
from typing import Any, Optional, Sequence

__all__ = ["msda", "KDIR"]

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TB16, TB32 = 2048, 4096
PAD_LOGIT = -1.0e4


def msda(value: Any, loc: Any, attn: Any, *, points: int, nq: int, sub: int = 1,
         segments: Optional[Sequence[int]] = None, hdiv: int = 1, att_col0: int = 0, loc_hs: int = 0,
         loc_off: int = 0, seg_table: Any = None, memory_config: Any = None, fast_tilize: bool = False,
         debug: Sequence[str] = (), softmax: Any = False, base: Any = None, fidelity: Optional[str] = None) -> Any:
    """See the module docstring. ``softmax``: False (``attn`` holds weights), True (compact logits, softmax over
    each head block's ``points`` columns) or ``"joint"`` (``attn`` ``[1, 1, Q, H * 32]`` logits, the softmax over all
    32 columns of a head and this call's weights in columns ``att_col0 + p``: the 4-level cross-attention).
    ``base``: with ``loc`` the fp32 sampling projection in Q16.16 units, the fp32 ``[1, 1, Q, 64]`` anchor table the
    kernel adds (columns ``loc_off % 64 + 2p + (x, y)``)."""
    import ttnn

    dev = value.device()
    p = int(points)
    if loc_hs:
        _, nh_l, qp, cols = (int(loc.shape[i]) for i in range(4))
        # head blocks: the head split attn's dim 1, or (softmax) the compact logits' columns / points
        nh = (int(attn.shape[-1]) // 32 if softmax == "joint" else int(attn.shape[-1]) // int(points)) if softmax \
            else int(attn.shape[1])
        if nh_l != 1 or cols % 32:
            raise ValueError(f"msda: merged loc {tuple(loc.shape)}")
        ltw = cols // 32
        if (loc_off % 32) + 2 * p > 32 or loc_hs < 2 * p or not (32 % loc_hs == 0 or loc_hs % 32 == 0):
            raise ValueError(f"msda: loc_hs {loc_hs} / loc_off {loc_off} for {p} points")
    else:
        _, nh, qp, cols = (int(loc.shape[i]) for i in range(4))
        ltw = 0
        if cols != 32:
            raise ValueError(f"msda: head-split loc {tuple(loc.shape)}")
    if value.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("msda: value must be ROW_MAJOR stick maps (N, h, w, 32), pair maps (N, h, w + 1, 64) or "
                         "quad maps (N, h + 1, w + 1, 128)")
    quads = int(value.shape[-1]) == 128
    pairs = int(value.shape[-1]) == 64
    n, hv, wv, d = (int(value.shape[i]) for i in range(4))
    if pairs:
        wv, d = wv - 1, 32
    if quads:
        hv, wv, d = hv - 1, wv - 1, 32
    elif not quads and value.memory_config().buffer_type != ttnn.BufferType.L1:
        raise ValueError("msda: stick maps must be in L1 (32-byte reads at 32-byte offsets)")
    if d != 32:
        raise ValueError(f"msda: head dim {d}")
    vsrc = 4 if quads else (2 if pairs else 0)
    nb = -(-qp // 32)
    if segments is not None:
        segs = [int(s) for s in segments]
        if not 1 <= len(segs) <= 8 or (seg_table is None and (any(s % 32 for s in segs) or sum(segs) != nb * 32)):
            raise ValueError(f"msda: segments {segs} for {nb * 32} rows")
        sub = len(segs)
        ends = []
        acc = 0
        for s in segs:
            acc += s // 32
            ends.append(acc)
        ends += [nb] * (8 - len(ends))
        nseg = len(segs)
    else:
        if nb % int(sub):
            raise ValueError(f"msda: {nb} blocks over {sub} maps")
        ends, nseg = [0] * 8, 0
    if n != (nh // int(hdiv)) * int(sub) or nh % int(hdiv):
        raise ValueError(f"msda: {n} value maps for {nh} head blocks / {hdiv} x {sub}")
    if int(att_col0) + p > 32 or p % 2 or p > 8:
        raise ValueError(f"msda: points {p}, att_col0 {att_col0}")
    joint = softmax == "joint"
    if softmax and (not loc_hs or int(attn.shape[1]) != 1 or (nh * p) % 32 or (att_col0 and not joint)):
        raise ValueError(f"msda: the in-kernel softmax needs the compact loc and logits [1, 1, Q, H * P], got "
                         f"{tuple(attn.shape)}")
    at_tw = (nh if joint else nh * p // 32) if softmax else 0
    if base is not None and (loc.dtype != ttnn.float32 or base.dtype != ttnn.float32 or not loc_hs
                             or int(base.shape[-1]) != 64 or int(base.shape[-2]) != int(loc.shape[-2])):
        raise ValueError("msda: base needs the fp32 merged sampling projection and an fp32 [1, 1, Q, 64] table")
    if base is None and loc.dtype != ttnn.int32:
        raise ValueError(f"msda: loc {loc.dtype} (int32) without a base table")
    if attn.dtype != ttnn.float32:
        raise ValueError(f"msda: loc {loc.dtype} (int32) / attn {attn.dtype} (float32)")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, int(nq), nh * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nwork = nb * nh
    nc = gx * gy
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    ns = 2 * p

    def cb(idx, pages, dtype, size):
        return ttnn.CBDescriptor(total_size=pages * size, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)])

    cbs = [cb(0, 2 * ns, ttnn.bfloat16, TB16), cb(1, 2 * ns, ttnn.bfloat16, TB16),
           cb(2, 6, ttnn.float32, TB32), cb(3, 6, ttnn.float32, TB32),
           cb(4, p, ttnn.bfloat16, TB16), cb(5, 8, ttnn.float32, TB32), cb(6, 1, ttnn.float32, TB32),
           cb(7, 2, ttnn.int32, TB32), cb(8, 2, ttnn.int32, TB32), cb(16, 2, ttnn.bfloat16, TB16)]
    if pairs or quads:
        cbs += [cb(19, ns, ttnn.bfloat16, TB16), cb(20, ns, ttnn.bfloat16, TB16)]
    if base is not None:
        cbs += [cb(21, 1, ttnn.float32, TB32), cb(22, 1, ttnn.float32, TB32)]
    if softmax:
        cbs += [cb(9, 2, ttnn.float32, TB32), cb(10, 1, ttnn.float32, TB32), cb(11, 1, ttnn.float32, TB32),
                cb(12, 2, ttnn.float32, TB32), cb(13, 2, ttnn.float32, TB32), cb(14, 1, ttnn.float32, TB32),
                cb(15, 1, ttnn.float32, TB32), cb(17, 1, ttnn.float32, TB32), cb(18, 2, ttnn.float32, TB32)]

    def acc_args(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    accs = acc_args(value) + acc_args(loc) + acc_args(attn) + acc_args(out) + acc_args(seg_table if seg_table is not None else out) + \
        acc_args(base if base is not None else out)
    geom = [hv, wv, int(nq), nb, nh, int(sub), p, nwork, nc, gx]
    pad_bits = struct.unpack("<I", struct.pack("<f", PAD_LOGIT))[0]
    tail = [int(loc_hs), ltw, (2 if joint else 1) if softmax else 0, at_tw, pad_bits]
    ext = [int(hdiv), int(att_col0), int(loc_off), nseg] + ends + [int(seg_table is not None), int(base is not None)]
    rd_ct = [0, 0, 0, 2, 7, 4, 16] + geom + [0, 1, vsrc, 0, 0] + tail + ext + accs
    wr_ct = [0, 1, 1, 3, 8, 4, 16] + geom + [1, 0, vsrc, 0, 0] + tail + ext + accs
    skipp = (pairs or quads) and not softmax and os.environ.get("AE_MSDA_SKIPP", "1") != "0"
    # [5]: strided items (= reader); [7]: staging blocks per point to tilize: 0 none, 1 two-tile pairs, 2 four-tile quads
    cp_ct = [0, p, nwork, nc, gx, int(skipp), int(bool(softmax)), 2 if quads else int(pairs)]
    common = [value.buffer_address(), loc.buffer_address(), attn.buffer_address(), out.buffer_address(),
              (seg_table if seg_table is not None else out).buffer_address(),
              (base if base is not None else out).buffer_address()]
    um = [ttnn.UnpackToDestMode.Default] * 64
    for i in (2, 3, 6, 12, 13):
        um[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    fid = getattr(ttnn.MathFidelity, fidelity or os.environ.get("AE_MSDA_FIDELITY", "HiFi4"))
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
    ccfg.unpack_to_dest_mode = um
    defines = [("MSDA_K_FAST_TILIZE", "1")] if (fast_tilize or pairs or quads) else []
    # the products as one column-broadcast FPU multiply per (point, corner) (point p's columns at 4 p: the softmax
    # logits, masks, geo and weights; msda_cm's form, bit for bit) for the compact-softmax self-attention
    if softmax and not joint and pairs and p <= 4 and os.environ.get("AE_MSDA_COLB", "1") != "0":
        defines.append(("MSDA_K_COLB", "1"))
    if skipp:
        defines.append(("MSDA_K_SKIPP", "1"))   # no reads for points entirely outside the map
    dbg = list(debug) + [d for d in os.environ.get("AE_MSDA_DEBUG", "").split(",") if d]   # probes (wrong outputs)
    defines += [(f"MSDA_K_{d.upper()}", "1") for d in dbg]   # NOREAD / NOSTEPS: bottleneck probes only
    SRC = ttnn.KernelDescriptor.SourceType.FILE_PATH

    def kd(name, ct, common_args, config):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, name), source_type=SRC, core_ranges=crs,
                                     compile_time_args=ct, defines=list(defines), runtime_args=ttnn.RuntimeArgs(),
                                     common_runtime_args=common_args, config=config)

    ks = [kd("msda_k_reader.cpp", rd_ct, common, ttnn.ReaderConfigDescriptor()),
          kd("msda_k_reader.cpp", wr_ct, common, ttnn.WriterConfigDescriptor()),
          kd("msda_k_compute.cpp", cp_ct, [], ccfg)]
    ios = [value, loc, attn] + ([seg_table] if seg_table is not None else []) + \
        ([base] if base is not None else []) + [out]
    ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out
