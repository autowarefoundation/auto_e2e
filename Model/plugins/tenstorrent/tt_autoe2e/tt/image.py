# SPDX-License-Identifier: Apache-2.0
"""The image branch on the device: ResNet-50 (timm / torchvision layout, BatchNorm folded) + AutoE2E's FPN (4 levels
of 256 channels at strides 8, 16, 32, 64), cameras as batch.

Upstream: ``Model/model_components/backbone.py`` (the ``bevformer_v2`` input profile: the ImageNet-normalised tile
is turned back into BGR 0-255 minus the BEVFormer mean before the backbone; :func:`backbone_input` does it on the
host in fp32), timm ``resnet50`` ``features_only`` (C3, C4, C5 used), ``feature_pyramid.py``: 1 x 1 laterals,
top-down nearest x2 adds, 3 x 3 output convs, the 4th level a 3 x 3 stride-2 conv on ``relu(P5)``.

Weights from the checkpoint tree (``reference/tree.py``), BatchNorm (eps 1e-5) folded into the convs in float64.
Output: 4 FeatureMaps with rows ``[1, 1, N h w, 256]`` (camera-major), the layout ``tt/encoder.py`` consumes.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import numpy as np

from ..ttaw.models.resnet import ConvParams, ResNetStages, ResNetStem, conv_factory, mmdet_names
from ..ttaw.ops.conv import Conv2d, FeatureMap, residual_add
from ..ttaw.ops.upsample import upsample_nearest

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")

PREFIX = "Reactive_E2E.Backbone.backbone"
FPN = "Reactive_E2E.FeatureFusion.feature_pyramid"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
BGR_MEAN = np.array([103.53, 116.28, 123.675], np.float32)
BN_EPS = 1e-5
PREC = os.environ.get("AE_PREC_IMG", "HiFi4+fp32+l1acc")


def backbone_input(tiles: np.ndarray) -> np.ndarray:
    """ImageNet-normalised RGB tiles ``[N, 3, H, W]`` -> the backbone's input, NHWC float32: ``(x std + mean)``
    flipped to BGR, x 255, minus the BGR mean (upstream ``Backbone.forward``, same float32 operations)."""
    x = np.asarray(tiles, np.float32)
    x = x * IMAGENET_STD.reshape(1, 3, 1, 1) + IMAGENET_MEAN.reshape(1, 3, 1, 1)
    x = x[:, ::-1] * np.float32(255.0) - BGR_MEAN.reshape(1, 3, 1, 1)
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1), np.float32)


def _arr(t) -> np.ndarray:
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t, np.float32)


def fold_bn(state: Dict[str, Any], conv: str, bn: str) -> Tuple[np.ndarray, np.ndarray]:
    w = _arr(state[conv + ".weight"]).astype(np.float64)
    g, b = _arr(state[bn + ".weight"]).astype(np.float64), _arr(state[bn + ".bias"]).astype(np.float64)
    m, v = _arr(state[bn + ".running_mean"]).astype(np.float64), _arr(state[bn + ".running_var"]).astype(np.float64)
    s = g / np.sqrt(v + BN_EPS)
    bias = b - m * s
    if conv + ".bias" in state:
        bias = bias + _arr(state[conv + ".bias"]) * s
    return (w * s[:, None, None, None]).astype(np.float32), bias.astype(np.float32)


def s2d_conv1_weight(w: np.ndarray, pad_c: int = 32) -> np.ndarray:
    """Exact rewrite of ``conv1`` (7 x 7, stride 2, padding 3, Cin = 3) as a 4 x 4 stride-1 conv with padding
    ``(top=2, bottom=1, left=2, right=1)`` on 2 x 2 space-to-depth superpixels zero-padded to ``pad_c`` channels:
    superpixel channel ``(2 py + px) * 3 + c`` holds pixel ``(2 sy + py, 2 sx + px, c)``."""
    w = np.asarray(w, np.float32)
    if w.ndim != 4 or w.shape[1:] != (3, 7, 7):
        raise ValueError(f"s2d_conv1_weight: expected [Cout, 3, 7, 7], got {w.shape}")
    if pad_c < 12:
        raise ValueError(f"s2d_conv1_weight: pad_c must be >= 12, got {pad_c}")
    out = np.zeros((w.shape[0], int(pad_c), 4, 4), np.float32)
    for ky in range(7):
        kh, py = divmod(ky + 1, 2)
        for kx in range(7):
            kw, px = divmod(kx + 1, 2)
            d0 = (py * 2 + px) * 3
            out[:, d0:d0 + 3, kh, kw] = w[:, :, ky, kx]
    return np.ascontiguousarray(out, np.float32)


def img_s2d_tile(x: Any, n: int, h: int, w: int) -> Any:
    """Fused 2 x 2 space-to-depth + 32-ch zero-pad + tilize (kernel ``img_s2d_tile.cpp``):
    ROW_MAJOR DRAM ``[1, 1, N * H, W * 3]`` bf16 -> TILE DRAM ``[1, 1, N * (H / 2) * (W / 2), 32]`` bf16.
    Replaces the 6-byte RM reshape (Blackhole SYS-1419 single-kernel fallback) with 64 B aligned reads and
    2048 B TILE writes from a single RISC per core."""
    import ttnn

    n, h, w = int(n), int(h), int(w)
    if h <= 0 or h % 2 or w <= 0 or w % 64:
        raise ValueError(f"img_s2d_tile: need even H and W multiple of 64, got {h} x {w}")
    if x.layout != ttnn.ROW_MAJOR_LAYOUT or x.dtype != ttnn.bfloat16 or tuple(int(s) for s in x.shape) != (1, 1, n * h, w * 3):
        raise ValueError(f"img_s2d_tile: expected bf16 ROW_MAJOR (1, 1, {n * h}, {w * 3}), got {x.dtype} {x.layout} "
                         f"{tuple(int(s) for s in x.shape)}")
    dev = x.device()
    out_rows = n * (h // 2) * (w // 2)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, out_rows, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    tiles_per_row = w // 64
    ntiles = out_rows // 32
    nc = max(1, min(ntiles, gx * gy))
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    cbs = [
        ttnn.CBDescriptor(total_size=2 * 768, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint8, page_size=768)]),
        ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)]),
    ]
    ct = [ntiles, nc, gx, tiles_per_row, w * 6] \
        + list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) \
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "img_s2d_tile.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                              compile_time_args=ct, defines=[], runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[x.buffer_address(), out.buffer_address()],
                              config=ttnn.ReaderConfigDescriptor())
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    return out


def resnet_provider(state: Dict[str, Any], prefix: str = PREFIX, *, stem_s2d: bool = False):
    """``provider(module) -> ConvParams`` for timm / torchvision ResNet-50 module names under ``prefix``."""

    def provider(module: str) -> ConvParams:
        rel = module[len(prefix) + 1:]
        if rel == "conv1":
            w, b = fold_bn(state, module, prefix + ".bn1")
            if stem_s2d:
                return ConvParams(s2d_conv1_weight(w, 32), b, stride=(1, 1), padding=(2, 1, 2, 1))
            return ConvParams(w, b, stride=(2, 2), padding=(3, 3, 3, 3))
        parts = rel.split(".")                                   # layerX, Y, convK | downsample, 0
        stage = int(parts[0][5:])
        block = int(parts[1])
        if parts[2] == "downsample":
            w, b = fold_bn(state, module, module[:-2] + ".1")
            s = 2 if stage > 1 else 1
            return ConvParams(w, b, stride=(s, s), padding=(0, 0, 0, 0))
        k = int(parts[2][4:])
        w, b = fold_bn(state, module, module[:-5] + f"bn{k}")
        if k == 2:
            s = 2 if (stage > 1 and block == 0) else 1
            return ConvParams(w, b, stride=(s, s), padding=(1, 1, 1, 1))
        return ConvParams(w, b, stride=(1, 1), padding=(0, 0, 0, 0))

    return provider


def state_dict_of(tree_root) -> Dict[str, Any]:
    """Flatten a ``reference/tree`` Node back into a ``{name: tensor}`` dict."""
    out: Dict[str, Any] = {}

    def walk(node, path):
        c = getattr(node, "_c", None)
        if c is None:
            if isinstance(node, list):
                for i, n in enumerate(node):
                    walk(n, f"{path}.{i}")
            else:
                out[path] = node
            return
        for k, v in c.items():
            walk(v, f"{path}.{k}" if path else k)

    walk(tree_root, "")
    return out


class TtImageBranch:
    """ResNet-50 + FPN for ``batch`` square images of ``size`` px: ``__call__(fm) -> [P3, P4, P5, P6]``."""

    def __init__(self, state: Dict[str, Any], *, precision: str = PREC, stem_s2d: bool = False):
        self.stem_s2d = bool(stem_s2d)
        prov = resnet_provider(state, stem_s2d=self.stem_s2d)
        # double-buffered activations / weights in every conv (AE_IMG_DBUF=1: no gain measured, outputs not bitwise
        # equal; off)
        cc = dict(enable_act_double_buffer=True, enable_weights_double_buffer=True) \
            if os.environ.get("AE_IMG_DBUF", "0") != "0" else None
        fac = conv_factory(precision, conv_config=cc)
        self.stem = ResNetStem(prov, PREFIX + ".conv1", factory=fac)
        self.stages = ResNetStages(prov, mmdet_names(PREFIX), [3, 4, 6, 3], block="bottleneck", factory=fac)
        def lat(i):
            return _arr(state[f"{FPN}.lateral_convs.{i}.weight"]), _arr(state[f"{FPN}.lateral_convs.{i}.bias"])

        def out(i):
            return _arr(state[f"{FPN}.fpn_convs.{i}.weight"]), _arr(state[f"{FPN}.fpn_convs.{i}.bias"])

        self.lateral = [Conv2d(*lat(i), padding=0, precision=precision, name=f"fpn.lateral{i}") for i in range(3)]
        self.fpn = [Conv2d(*out(i), padding=1, precision=precision, name=f"fpn.out{i}") for i in range(3)]
        self.fpn.append(Conv2d(*out(3), stride=2, padding=1, precision=precision, name="fpn.out3"))

    def __call__(self, x: FeatureMap) -> List[FeatureMap]:
        import ttnn

        s = self.stem(x)
        c3, c4, c5 = self.stages(s, keep=(1, 2, 3))
        s.deallocate()
        lats = [conv(c) for conv, c in zip(self.lateral, (c3, c4, c5))]
        for c in (c3, c4, c5):
            c.deallocate()
        for i in (2, 1):
            up = upsample_nearest(lats[i], 2)
            nxt = residual_add(lats[i - 1], up)
            up.deallocate()
            lats[i - 1].deallocate()
            lats[i - 1] = nxt
        outs = [conv(lat_fm) for conv, lat_fm in zip(self.fpn[:3], lats)]
        for lat_fm in lats:
            lat_fm.deallocate()
        r = outs[2].with_tensor(ttnn.relu(outs[2].tensor))
        outs.append(self.fpn[3](r))
        r.deallocate()
        return outs
