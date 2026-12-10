# SPDX-License-Identifier: Apache-2.0
"""``AutoE2E``: the Python API of the AutoE2E (Reactive v1.0, KITScenes checkpoint) port on one p150.

    from tt_autoe2e.api import AutoE2E
    model = AutoE2E.from_pretrained()            # AutowareFoundation/auto_e2e at the pinned commit
    out = model(images={"front": rgb, ...}, calibration={"cameras": {...}},
                stream={"id": "car0", "reset": False, "T_world_from_ego": pose},
                inputs={"egomotion_history": ego, "map_context": raster, "route_mask": route})
    out.poses                                     # [64, 6]: x, y, yaw, speed, accel, curvature (10 Hz, 6.4 s)

One call = one step of a stream on the model's 500 ms history grid (call it at 2 Hz per stream). The device keeps
the FPN pyramids of the stream's last 7 steps; the host keeps their projection matrices and ego poses, so the
history projections (current ego -> each past image) are ``P_k inv(T_world_from_ego_k) T_world_from_ego_now``, as
upstream builds them. A new stream id or ``reset`` starts with the current step copied into all 7 history slots
(history projections = the current ones): upstream's no-history behaviour (the current BEV repeated); ``meta.
history_steps`` says how many real past steps the answer used.

Inputs (per step):

- ``images``: the 6 cameras ``front, front_left, front_right, rear_left, rear, rear_right`` (RGB, any size); the
  front camera is resized to 1024 x 1024 (the native-front branch) and its 512 view taken from that with an
  antialiased bilinear resize, the others resized to 512 x 512 (PIL bilinear, anisotropic: upstream's KITScenes
  loader);
- ``calibration``: per camera ``intrinsics`` (K of the image as sent) and ``T_ref_from_camera`` (camera -> the
  model's ego frame: KITScenes' reference frame, x forward, y left, z up, origin 2.1 m above the road);
- ``stream``: ``id``, ``reset``, ``T_world_from_ego`` (4 x 4);
- ``inputs``: ``egomotion_history`` [256] (64 x [speed m/s, acceleration m/s^2, yaw rate rad/s, curvature 1/m],
  10 Hz, oldest first, ending 0.1 s before now; the KITScenes policy zeroes the last acceleration), optional
  ``map_context`` [14, 450, 300] and ``route_mask`` [2, 450, 300] (upstream's navigation rasters: 0.4 m/px, ego FLU,
  rows front -> rear; absent = invalid, the model then runs without them).
"""
from __future__ import annotations

import collections
import hashlib
import threading
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .ttaw import io as tio
from .ttaw.api_base import ModelBase
from .ttaw.outputs import Trajectory

CKPT = "models/kitscenes-epoch-5/checkpoint.pt"
CALIB_DIR = __import__("pathlib").Path(__file__).resolve().parent / "calib"
CKPT_SHA256 = "120a21639d9767d512eea645be0a83b01476c9e0366a8b957ac51b7ead1bd762"
COLUMNS = ("x", "y", "yaw", "speed", "accel", "curvature")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def resize_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    """PIL bilinear resize to ``size`` x ``size`` (uint8 RGB), as upstream's KITScenes loader."""
    a = np.ascontiguousarray(rgb, np.uint8)
    if a.ndim == 3 and a.shape[0] == size and a.shape[1] == size:
        return a
    from PIL import Image

    if a.ndim == 3 and a.shape[2] == 3:
        im = Image.frombuffer("RGB", (a.shape[1], a.shape[0]), a, "raw", "RGB", 0, 1)
    else:
        im = Image.fromarray(a)
    return np.ascontiguousarray(np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), np.uint8))


def normalized(rgb: np.ndarray) -> np.ndarray:
    """uint8 HWC -> the loader's ImageNet-normalised CHW float32."""
    x = np.asarray(rgb, np.float32).transpose(2, 0, 1) / np.float32(255.0)
    return (x - IMAGENET_MEAN.reshape(3, 1, 1)) / IMAGENET_STD.reshape(3, 1, 1)


def _normalized_planes(rgb: np.ndarray) -> np.ndarray:
    """:func:`normalized` (CHW float32), the same float32 operations per element, run per channel plane on contiguous
    rows with scalar constants (numpy's broadcasting over a 3-wide last axis is ~5x slower)."""
    u = np.ascontiguousarray(np.asarray(rgb, np.uint8).transpose(2, 0, 1))
    out = np.empty(u.shape, np.float32)
    for c in range(3):
        t = out[c]
        np.divide(u[c], np.float32(255.0), out=t, dtype=np.float32)
        t -= IMAGENET_MEAN[c]
        t /= IMAGENET_STD[c]
    return out


def _backbone_planes(x: np.ndarray) -> np.ndarray:
    """``tt.image.backbone_input`` of one CHW normalised image, the same float32 operations per element (per plane,
    scalar constants) -> the backbone's HWC float32 input."""
    from .tt.image import BGR_MEAN, IMAGENET_MEAN as IM, IMAGENET_STD as IS

    planes = []
    for co in range(3):                          # BGR output channel co <- RGB channel 2 - co
        c = 2 - co
        t = x[c] * IS[c]
        t += IM[c]
        t *= np.float32(255.0)
        t -= BGR_MEAN[co]
        planes.append(t)
    try:
        import cv2

        return cv2.merge(planes)
    except ImportError:
        return np.ascontiguousarray(np.stack(planes, -1))


_BGR_LUT: Optional[np.ndarray] = None
_BGR_LUT_BF16: Optional[np.ndarray] = None


def _bgr_lut() -> np.ndarray:
    """Precomputed ``[3, 256]`` float32 LUT mapping uint8 RGB pixels directly to backbone BGR float32 values,
    reproducing the exact float32 ImageNet-normalise -> BGR-denormalise round-trip without per-pixel arithmetic."""
    global _BGR_LUT
    if _BGR_LUT is None:
        from .tt.image import BGR_MEAN, IMAGENET_MEAN as IM, IMAGENET_STD as IS

        k = np.arange(256, dtype=np.float32)
        lut = np.empty((3, 256), dtype=np.float32)
        for co in range(3):
            c = 2 - co
            n = (k / np.float32(255.0) - IM[c]) / IS[c]
            lut[co] = (n * IS[c] + IM[c]) * np.float32(255.0) - BGR_MEAN[co]
        _BGR_LUT = np.ascontiguousarray(lut, dtype=np.float32)
    return _BGR_LUT


def _bgr_lut_bf16() -> np.ndarray:
    """Precomputed ``[3, 256]`` uint16 RNE bfloat16 LUT bit-identical to ``float32_to_bf16_bits(_bgr_lut())``."""
    global _BGR_LUT_BF16
    if _BGR_LUT_BF16 is None:
        from .ttaw.tensors import float32_to_bf16_bits

        _BGR_LUT_BF16 = np.ascontiguousarray(float32_to_bf16_bits(_bgr_lut()), dtype=np.uint16)
    return _BGR_LUT_BF16


def _cam_input_bf16(rgb: np.ndarray, out_u16: np.ndarray) -> None:
    """Write side camera directly as BGR bfloat16 (uint16 bits) into contiguous ``out_u16`` ``[512, 512, 3]``."""
    from .host.geometry import _load_cm_geo

    u = np.ascontiguousarray(resize_rgb(rgb, 512), np.uint8)
    lib = _load_cm_geo()
    lut = _bgr_lut_bf16()
    if lib is not None:
        lib.rgb_u8_to_bgr_bf16_lut(u.ctypes.data, lut.ctypes.data, out_u16.ctypes.data, 512 * 512)
        return
    out_u16[..., 0] = lut[0][u[..., 2]]
    out_u16[..., 1] = lut[1][u[..., 1]]
    out_u16[..., 2] = lut[2][u[..., 0]]


def _front_inputs_bf16(rgb: np.ndarray, out1024_u16: np.ndarray, out512_u16: np.ndarray) -> None:
    """Write front camera (1024 and 2x AA 512 view) directly as BGR bfloat16 (uint16 bits) in one L1-resident pass."""
    from .host.geometry import _load_cm_geo
    from .ttaw.tensors import float32_to_bf16_bits

    u1024 = np.ascontiguousarray(resize_rgb(rgb, 1024), np.uint8)
    lib = _load_cm_geo()
    if lib is not None:
        lut_f32 = _bgr_lut()
        lut_bf16 = _bgr_lut_bf16()
        lib.front_u8_to_bgr_bf16_2x(u1024.ctypes.data, lut_f32.ctypes.data, lut_bf16.ctypes.data,
                                     out1024_u16.ctypes.data, out512_u16.ctypes.data, 1024, 1024)
        return
    f1024, f512 = front_inputs(u1024)
    np.copyto(out1024_u16, float32_to_bf16_bits(f1024[0]))
    np.copyto(out512_u16, float32_to_bf16_bits(f512))


def _rgb_u8_to_bgr_f32(u: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Contiguous uint8 RGB ``[H, W, 3]`` -> contiguous float32 BGR ``[H, W, 3]`` via :func:`_bgr_lut`."""
    from .host.geometry import _load_cm_geo

    u = np.ascontiguousarray(u, np.uint8)
    h, w = u.shape[:2]
    if out is None:
        out = np.empty((h, w, 3), np.float32)
    lut = _bgr_lut()
    lib = _load_cm_geo()
    if lib is not None:
        lib.rgb_u8_to_bgr_f32_lut(u.ctypes.data, lut.ctypes.data, out.ctypes.data, int(h * w))
        return out
    out[..., 0] = lut[0][u[..., 2]]
    out[..., 1] = lut[1][u[..., 1]]
    out[..., 2] = lut[2][u[..., 0]]
    return out


def cam_input(rgb: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """A side camera -> its backbone input ``[512, 512, 3]`` float32 = ``backbone_input(normalized(resize_rgb(rgb,
    512))[None])[0]`` bit for bit (``tests/host_prep.py``)."""
    return _rgb_u8_to_bgr_f32(resize_rgb(rgb, 512), out=out)


def front_inputs(rgb: np.ndarray, out512: Optional[np.ndarray] = None):
    """The front camera -> (backbone input of the 1024 tile ``[1, 1024, 1024, 3]``, of its 512 view ``[512, 512, 3]``),
    bit-identical on the 1024 tile and within <= 1 bf16 ULP on the 512 view (``tests/host_prep.py``)."""
    from .host.geometry import _load_cm_geo

    u1024 = resize_rgb(rgb, 1024)
    out1024 = np.empty((1, 1024, 1024, 3), np.float32)
    _rgb_u8_to_bgr_f32(u1024, out=out1024[0])
    if out512 is None:
        out512 = np.empty((512, 512, 3), np.float32)
    lib = _load_cm_geo()
    if lib is not None:
        lib.downsample2x_aa_hwc3(out1024.ctypes.data, out512.ctypes.data, 1024, 1024)
        return out1024, out512

    import torch
    import torch.nn.functional as F

    chw = np.ascontiguousarray(out1024[0].transpose(2, 0, 1))
    t512 = F.interpolate(torch.from_numpy(chw)[None], size=(512, 512), mode="bilinear", align_corners=False,
                         antialias=True)[0].numpy()
    np.copyto(out512, t512.transpose(1, 2, 0))
    return out1024, out512


def front_views(rgb: np.ndarray):
    """The front camera -> (1024 tile, its 512 view) normalised CHW: PIL bilinear to 1024, then
    ``F.interpolate(bilinear, antialias=True)`` to 512 (upstream ``pre_extracted.py``)."""
    import torch
    import torch.nn.functional as F

    t1024 = normalized(resize_rgb(rgb, 1024))
    t512 = F.interpolate(torch.from_numpy(t1024)[None], size=(512, 512), mode="bilinear", align_corners=False,
                         antialias=True)[0].numpy()
    return t1024, t512


def projection(K: np.ndarray, T_ref_from_camera: np.ndarray, wh, size: int) -> np.ndarray:
    """ego -> pixels of the ``size`` x ``size`` model input: ``diag(size / W, size / H, 1) K inv(T)[:3]``."""
    s = np.diag([size / float(wh[0]), size / float(wh[1]), 1.0])
    return (s @ np.asarray(K, np.float64) @ np.linalg.inv(np.asarray(T_ref_from_camera, np.float64))[:3]).astype(
        np.float64)


class AutoE2E(ModelBase):
    MODEL_NAME = "auto_e2e-p150"
    ENV_PREFIX = "AUTOE2E"
    DEFAULT_REPO = "AutowareFoundation/auto_e2e"
    DEFAULT_REVISION = "881e6a8367746da1eaae044a68077d0e7ce6fc1b"
    ALLOW_PATTERNS = [CKPT, "README.md"]
    WEIGHTS_LICENSE = "CC BY-NC-SA 4.0 (AutowareFoundation/auto_e2e model card)"
    INPUT_KIND = "multicam"
    CAMERA_ORDER = ("front", "front_left", "front_right", "rear_left", "rear", "rear_right")
    REQUIRE_CALIBRATION = True
    # named inputs, checked in _prepare (the rasters are optional, so no INPUT_SCHEMA: it makes every name required)
    INPUT_ARRAYS = {"egomotion_history": ((256,), "float32"), "map_context": ((14, None, None), "float32"),
                    "route_mask": ((2, None, None), "float32")}
    DEVICE_DEFAULTS = {"num_command_queues": 2, "trace_region_size": 768 << 20, "l1_small_size": 32768}

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        from .host import fastio
        from .reference.tree import load_tree
        from .tt.image import state_dict_of
        from .tt.runner import AutoE2EDevice

        path = self.weights_path / CKPT
        digest = _sha256(path)
        if digest != CKPT_SHA256:
            raise ValueError(f"{path}: sha256 {digest}, expected {CKPT_SHA256}")
        fastio.install()                     # fast base64 / JPEG decode of the request images (the same pixels)
        self.tree = load_tree(str(path))
        self.state = state_dict_of(self.tree)
        self.dev = AutoE2EDevice(self.device, self.tree)
        self._stream_lock = threading.RLock()
        self.stream_id: Optional[str] = None
        self.history: collections.deque = collections.deque(maxlen=7)    # (P [6, 3, 4], T_world_from_ego)
        self.real_steps = 0

    def _slock(self) -> threading.RLock:
        lk = getattr(self, "_stream_lock", None)
        if lk is None:
            lk = self._stream_lock = threading.RLock()
        return lk

    def _pool(self):
        if getattr(self, "_executor", None) is None:
            from concurrent.futures import ThreadPoolExecutor

            import os

            n = int(os.environ.get("AE_HOST_THREADS", "8"))
            self._executor = ThreadPoolExecutor(max_workers=n, thread_name_prefix="autoe2e-host")
        return self._executor

    def _warm_one(self, variant: Any) -> None:
        self.dev.capture()

    def default_warmup_variants(self):
        return ["default"]

    def _load_cameras_parallel(self, images: Any, calibration: Any) -> list:
        """``ttaw.io.load_cameras`` with per-camera image decoding / contiguity run in parallel on the host pool."""
        if images is None:
            raise tio.InputError(f"this model needs 'images': the cameras {list(self.CAMERA_ORDER)}")
        calib = tio.resolve_calibration(calibration, CALIB_DIR) if calibration is not None else None
        entries: list[tuple[Optional[str], Any]]
        if isinstance(images, Mapping) and not ({"camera", "image", "path", "data"} & set(images)):
            entries = [(str(k), v) for k, v in images.items()]
        else:
            seq = list(images) if isinstance(images, (list, tuple)) else [images]
            entries = [(None, v) for v in seq]
        pool = self._pool()
        futs = [pool.submit(tio.load_camera, v, name=k, calibration=calib, require_calibration=True)
                for k, v in entries]
        out = [f.result() for f in futs]
        names = [c.name for c in out]
        if len(set(names)) != len(names):
            raise tio.InputError(f"duplicate camera names in images: {names}")
        missing = [n for n in self.CAMERA_ORDER if n not in names]
        extra = [n for n in names if n not in self.CAMERA_ORDER]
        if missing or extra:
            raise tio.InputError(f"cameras must be exactly {list(self.CAMERA_ORDER)}; missing {missing}, "
                                 f"unexpected {extra}")
        by_name = {c.name: c for c in out}
        return [by_name[n] for n in self.CAMERA_ORDER]

    # ------------------------------------------------------------------ host
    def _prepare(self, *, images: Any = None, calibration: Any = None, stream: Optional[Mapping] = None,
                 inputs: Any = None, **_: Any) -> Dict[str, Any]:
        from .host import head as H
        from .host.geometry import bev_geometry, front_geometry

        pool = self._pool()
        cams_st = getattr(self.dev, "_cams_stage", None)
        front_st = getattr(self.dev, "_front_stage", None)
        use_stage = cams_st is not None and front_st is not None and cams_st.zero_copy and front_st.zero_copy

        # Fast fused 1-wave path: when images is a dict keyed by CAMERA_ORDER and zero-copy HostStaging is active,
        # submit per-camera (load_camera + resize + BGR bf16 LUT) immediately so image prep runs on the pool while
        # the main thread validates inputs/stream/pose in parallel (hot in L2, one threadpool barrier instead of two).
        fused_futs = None
        if (use_stage and cams_st is not None and front_st is not None
                and isinstance(images, Mapping)
                and not ({"camera", "image", "path", "data"} & set(images))
                and set(images.keys()) == set(self.CAMERA_ORDER)):
            calib = tio.resolve_calibration(calibration, CALIB_DIR) if calibration is not None else None
            cams_v = cams_st.view.reshape(6, 512, 512, 3)
            front_v = front_st.view.reshape(1024, 1024, 3)

            def _load_and_stage(i: int, name: str, val: Any):
                cam = tio.load_camera(val, name=name, calibration=calib, require_calibration=True)
                if i == 0:
                    _front_inputs_bf16(cam.image, front_v, cams_v[0])
                else:
                    _cam_input_bf16(cam.image, cams_v[i])
                return cam

            fused_futs = [pool.submit(_load_and_stage, i, n, images[n]) for i, n in enumerate(self.CAMERA_ORDER)]
        else:
            cams = self._load_cameras_parallel(images, calibration)

        if fused_futs is not None:
            def _drain_fused():
                for f in fused_futs:
                    try:
                        f.result()
                    except Exception:  # noqa: BLE001
                        pass

        try:
            if inputs is not None and not (isinstance(inputs, Mapping) and all(isinstance(v, np.ndarray)
                                                                               for v in inputs.values())):
                inputs = tio.load_named_arrays(inputs, None)
            inputs = dict(inputs or {})
            if "egomotion_history" not in inputs:
                raise tio.InputError("inputs.egomotion_history [256] is required")
            given = {k: inputs[k] for k in self.INPUT_ARRAYS if k in inputs}
            unknown = sorted(set(inputs) - set(self.INPUT_ARRAYS))
            if unknown:
                raise tio.InputError(f"inputs: unexpected {unknown} (expected {sorted(self.INPUT_ARRAYS)})")
            inputs = tio.check_named_arrays(given, {k: self.INPUT_ARRAYS[k] for k in given})
            stream = dict(stream or {})
            sid = str(stream.get("id", "default"))
            try:
                pose = np.asarray(stream.get("T_world_from_ego", np.eye(4)), np.float64).reshape(4, 4)
                if not np.isfinite(pose).all():
                    raise ValueError("non-finite values in T_world_from_ego")
                np.linalg.inv(pose)     # validate invertibility before it can ever enter self.history
            except (TypeError, ValueError, np.linalg.LinAlgError) as e:
                raise tio.InputError(f"stream.T_world_from_ego: {e}") from None

            with self._slock():
                reset = bool(stream.get("reset", False)) or sid != self.stream_id
                hist = list(self.history)

            if fused_futs is not None:
                assert cams_st is not None and front_st is not None
                cams = [f.result() for f in fused_futs]
                cams_in, front_in = cams_st.tensor, front_st.tensor
        except Exception:
            if fused_futs is not None:
                _drain_fused()
            raise

        try:
            P = np.zeros((6, 3, 4), np.float64)
            for i, cam in enumerate(cams):
                h, w = cam.image.shape[:2]
                if i == 0:
                    P_front = projection(cam.intrinsics, cam.T_ref_from_camera, (w, h), 1024)[None]
                P[i] = projection(cam.intrinsics, cam.T_ref_from_camera, (w, h), 512)
            hist_entries = [(P, pose)] * 7 if reset else hist
            P_hist = [Pk @ (np.linalg.inv(Tk) @ pose) for Pk, Tk in hist_entries]
        except (ValueError, np.linalg.LinAlgError) as e:
            raise tio.InputError(f"camera projection / pose: {e}") from None

        # 1) Finish fast camera prep if not already done by the fused 1-wave path above.
        if fused_futs is None:
            if use_stage and cams_st is not None and front_st is not None:
                cams_v = cams_st.view.reshape(6, 512, 512, 3)
                front_v = front_st.view.reshape(1024, 1024, 3)
                img_f = ([pool.submit(_front_inputs_bf16, cams[0].image, front_v, cams_v[0])]
                         + [pool.submit(_cam_input_bf16, cams[i].image, cams_v[i]) for i in range(1, 6)])
                for f in img_f:
                    f.result()
                cams_in, front_in = cams_st.tensor, front_st.tensor
            else:
                cams_in = np.empty((6, 512, 512, 3), np.float32)
                img_f = ([pool.submit(front_inputs, cams[0].image, cams_in[0])]
                         + [pool.submit(cam_input, cams[i].image, cams_in[i]) for i in range(1, 6)])
                front_in, _ = img_f[0].result()
                for f in img_f[1:]:
                    f.result()

        # 2) Submit deduplicated geometries now (awaited in _forward while step_img runs on the device).
        def _geo_checked(fn, *a):
            try:
                return fn(*a)
            except ValueError as e:
                raise tio.InputError(str(e)) from None

        mats = [p.astype(np.float32) for p in P_hist + [P]]
        uniq: Dict[bytes, Any] = {}
        for m in mats:
            key = m.tobytes()
            if key not in uniq:
                uniq[key] = pool.submit(_geo_checked, bev_geometry, m, 512)
        front_f = pool.submit(_geo_checked, front_geometry, P_front.astype(np.float32))
        geo_f = [uniq[m.tobytes()] for m in mats]

        mc, rm = inputs.get("map_context"), inputs.get("route_mask")
        map_valid, route_valid = mc is not None, rm is not None
        mc = np.zeros((14, 450, 300), np.float32) if mc is None else np.asarray(mc, np.float32)
        rm = np.zeros((2, mc.shape[1], mc.shape[2]), np.float32) if rm is None else np.asarray(rm, np.float32)

        def nav_rows():
            import torch

            nav, _ = H.navigation(self.state, mc, rm, map_valid, route_valid)
            # [Q, 256] bf16 rows for the device, converted here (on the pool) directly into HostStaging
            t = torch.from_numpy(np.ascontiguousarray(nav.reshape(256, -1).T)).to(torch.bfloat16)
            nav_st = getattr(self.dev, "_nav_stage", None)
            if nav_st is not None and nav_st.zero_copy:
                np.copyto(nav_st.view.reshape(-1), t.view(torch.uint16).numpy().reshape(-1))
                return nav_st.tensor
            return t

        ego = np.asarray(inputs["egomotion_history"], np.float32).reshape(64, 4).copy()
        ego[-1, 1] = 0.0                          # the KITScenes policy: mask the latest history acceleration
        return {"cams": cams_in, "front": front_in, "geo_f": geo_f, "front_f": front_f,
                "nav_fn": nav_rows, "ego": ego.reshape(-1),
                "v0": float(ego[-1, 0]), "reset": reset, "sid": sid, "P": P, "pose": pose,
                "map_valid": map_valid, "route_valid": route_valid}

    def _forward(self, prep: Dict[str, Any]) -> Any:
        def _await_geos():
            try:
                return [f.result() for f in prep["geo_f"]], prep["front_f"].result()
            except ValueError as e:
                if isinstance(e, tio.InputError):
                    raise
                raise tio.InputError(str(e)) from None

        if prep["reset"]:
            # Validate geometry before priming the device ring so invalid inputs never corrupt an active stream.
            geos, geo_front = _await_geos()
            self.dev.prime_repeat(prep["cams"])
            if self.dev.split:
                self.dev.step_images(prep["cams"], prep["front"])
                self.dev.step_frames(geos, geo_front)
            else:
                self.dev.step_begin(prep["cams"], prep["front"], geos, geo_front)
        elif self.dev.split:
            # Image branch starts on the device while the pool finishes the C++ geometry (<8 ms, zero contention).
            self.dev.step_images(prep["cams"], prep["front"])
            geos, geo_front = _await_geos()
            self.dev.step_frames(geos, geo_front)
        else:
            geos, geo_front = _await_geos()
            self.dev.step_begin(prep["cams"], prep["front"], geos, geo_front)

        # Launch navigation AFTER geometry finishes so PyTorch OpenMP never contends with cm_geometry_fast;
        # step_bev (~550 ms on device) hides navigation (~280 ms on host) completely.
        nav_f = self._pool().submit(prep["nav_fn"])
        fused = self.dev.step_end(nav_f.result(), bf16=True)     # torch bf16 view (planner converts rows)

        # Commit stream state ONLY AFTER the device step succeeds so exceptions never corrupt stream state.
        with self._slock():
            if prep["reset"]:
                self.stream_id = prep["sid"]
                self.history.clear()
                self.history.extend([(prep["P"], prep["pose"])] * 7)
                history_steps = 0
                self.history.append((prep["P"], prep["pose"]))
                self.real_steps = 1
            else:
                history_steps = self.real_steps
                self.history.append((prep["P"], prep["pose"]))
                self.real_steps = min(self.real_steps + 1, 7)
        return fused, history_steps

    def _postprocess(self, raw: Any, prep: Dict[str, Any], params: Dict[str, Any]) -> Trajectory:
        from .host import head as H

        fused, history_steps = raw
        ctrl = H.planner(self.state, fused, H.normalize_egomotion(prep["ego"]))
        xy, heading, speed = H.rollout(ctrl, prep["v0"])
        poses = np.concatenate([xy, heading[:, None], speed[:, None], ctrl], axis=1)
        return Trajectory(poses=poses, columns=COLUMNS, model=self.MODEL_NAME, frame_id="ego",
                          meta={"history_steps": int(history_steps), "stream_id": prep["sid"],
                                "reset": bool(prep["reset"]), "map_valid": prep["map_valid"],
                                "route_valid": prep["route_valid"], "dt_s": 0.1})

    def _release(self) -> None:
        ex = getattr(self, "_executor", None)
        if ex is not None:
            ex.shutdown(wait=True)
            self._executor = None
        dev = getattr(self, "dev", None)
        if dev is not None:
            dev.release()
