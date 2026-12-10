# SPDX-License-Identifier: Apache-2.0
"""Client and policy wrappers for running AutoE2E on Tenstorrent Blackhole.

Two execution modes are provided:

1. :class:`TenstorrentHttpClient` — talks to a running ``tt serve changh95/auto_e2e-p150``
   HTTP server (standard library + NumPy + Pillow only; no ``tt-metal`` install required).
2. :class:`TenstorrentPolicy` — runs directly on-chip via :class:`tt_autoe2e.api.AutoE2E`
   when ``ttnn`` is installed, or delegates to :class:`TenstorrentHttpClient` when given
   ``server_url``.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

CAMERA_ORDER: tuple[str, ...] = (
    "front",
    "front_left",
    "front_right",
    "rear_left",
    "rear",
    "rear_right",
)


@dataclass(frozen=True)
class TenstorrentPrediction:
    """Structured prediction returned by Tenstorrent AutoE2E."""

    trajectory: np.ndarray  # [64, 6]: x, y, yaw, speed, accel, curvature
    controls: np.ndarray  # [64, 2]: accel, curvature
    meta: dict[str, Any]
    timing_ms: dict[str, float]


def _encode_image_b64(
    image: np.ndarray | Image.Image | str | Path,
    *,
    jpeg_quality: int = 95,
) -> str:
    """Encode an RGB array, PIL image, or image path to base64 JPEG/PNG."""
    if isinstance(image, (str, Path)):
        return base64.b64encode(Path(image).read_bytes()).decode("ascii")
    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"expected HxWx3 RGB image, got shape {tuple(arr.shape)}"
            )
        if arr.dtype != np.uint8:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=jpeg_quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_inputs_npz_b64(
    egomotion_history: np.ndarray,
    map_context: np.ndarray | None = None,
    route_mask: np.ndarray | None = None,
) -> str:
    """Pack AutoE2E scalar/raster inputs into a base64 ``.npz`` payload."""
    arrays: dict[str, np.ndarray] = {
        "egomotion_history": np.asarray(egomotion_history, dtype=np.float32)
        .reshape(256),
    }
    if map_context is not None:
        arrays["map_context"] = np.asarray(map_context, dtype=np.float32)
    if route_mask is not None:
        arrays["route_mask"] = np.asarray(route_mask, dtype=np.float32)
    buf = io.BytesIO()
    np.savez(buf, **arrays)  # type: ignore[arg-type]
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TenstorrentHttpClient:
    """HTTP client for ``tt serve changh95/auto_e2e-p150`` (no ``ttnn`` required)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:20000",
        *,
        timeout_s: float = 30.0,
        stream_id: str = "autoe2e",
        jpeg_quality: int = 95,
    ) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.stream_id = str(stream_id)
        self.jpeg_quality = int(jpeg_quality)

    def _get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def health(self) -> dict[str, Any]:
        """Return ``GET /health`` response."""
        return self._get_json("/health")

    def info(self) -> dict[str, Any]:
        """Return ``GET /info`` response."""
        return self._get_json("/info")

    def predict(
        self,
        *,
        images: Mapping[str, np.ndarray | Image.Image | str | Path],
        calibration: Mapping[str, Any],
        egomotion_history: np.ndarray,
        t_world_from_ego: np.ndarray | Sequence[Sequence[float]] | None = None,
        map_context: np.ndarray | None = None,
        route_mask: np.ndarray | None = None,
        reset: bool = False,
        stream_id: str | None = None,
    ) -> TenstorrentPrediction:
        """Send one 500 ms step to ``POST /predict`` and decode the response."""
        missing = [name for name in CAMERA_ORDER if name not in images]
        if missing:
            raise ValueError(
                f"images missing required camera(s): {missing} "
                f"(expected {list(CAMERA_ORDER)})"
            )
        pose = (
            np.eye(4, dtype=np.float64)
            if t_world_from_ego is None
            else np.asarray(t_world_from_ego, dtype=np.float64).reshape(4, 4)
        )
        payload = {
            "images": [
                {
                    "camera": name,
                    "data": _encode_image_b64(
                        images[name], jpeg_quality=self.jpeg_quality
                    ),
                }
                for name in CAMERA_ORDER
            ],
            "calibration": _jsonify(calibration),
            "stream": {
                "id": stream_id or self.stream_id,
                "reset": bool(reset),
                "T_world_from_ego": pose.tolist(),
            },
            "inputs": {
                "format": "npz",
                "data": _encode_inputs_npz_b64(
                    egomotion_history,
                    map_context=map_context,
                    route_mask=route_mask,
                ),
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/predict",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(
                f"Tenstorrent server returned HTTP {exc.code}: {detail}"
            ) from exc

        traj = np.asarray(data["trajectory"], dtype=np.float32).reshape(-1, 6)
        controls = np.ascontiguousarray(traj[:, 4:6], dtype=np.float32)
        timing = {
            str(k): float(v)
            for k, v in (data.get("timing_ms") or {}).items()
            if isinstance(v, (int, float))
        }
        return TenstorrentPrediction(
            trajectory=traj,
            controls=controls,
            meta=dict(data.get("meta") or {}),
            timing_ms=timing,
        )


class TenstorrentPolicy:
    """Unified AutoE2E policy interface for Tenstorrent Blackhole (native or HTTP).

    Pass ``server_url`` to run against a ``tt serve changh95/auto_e2e-p150`` container,
    or pass ``weights`` (checkpoint directory or HF repo id) on a Tenstorrent Blackhole
    host with ``ttnn`` installed to run natively on-chip at ~2.04 Hz.
    """

    def __init__(
        self,
        *,
        weights: str | Path | None = None,
        server_url: str | None = None,
        stream_id: str = "autoe2e",
        timeout_s: float = 30.0,
    ) -> None:
        if server_url is not None:
            self._http: TenstorrentHttpClient | None = TenstorrentHttpClient(
                server_url, timeout_s=timeout_s, stream_id=stream_id
            )
            self._native: Any = None
        else:
            from .api import AutoE2E

            self._http = None
            self._native = AutoE2E.from_pretrained(
                None if weights is None else str(weights)
            )
        self.stream_id = stream_id

    def predict(
        self,
        *,
        images: Mapping[str, Any],
        calibration: Mapping[str, Any],
        egomotion_history: np.ndarray,
        t_world_from_ego: np.ndarray | Sequence[Sequence[float]] | None = None,
        map_context: np.ndarray | None = None,
        route_mask: np.ndarray | None = None,
        reset: bool = False,
        stream_id: str | None = None,
    ) -> TenstorrentPrediction:
        """Run one stateful 500 ms step and return trajectory + controls."""
        if self._http is not None:
            return self._http.predict(
                images=images,
                calibration=calibration,
                egomotion_history=egomotion_history,
                t_world_from_ego=t_world_from_ego,
                map_context=map_context,
                route_mask=route_mask,
                reset=reset,
                stream_id=stream_id or self.stream_id,
            )
        inputs: dict[str, np.ndarray] = {
            "egomotion_history": np.asarray(egomotion_history, dtype=np.float32)
            .reshape(256),
        }
        if map_context is not None:
            inputs["map_context"] = np.asarray(map_context, dtype=np.float32)
        if route_mask is not None:
            inputs["route_mask"] = np.asarray(route_mask, dtype=np.float32)
        pose = (
            np.eye(4, dtype=np.float64)
            if t_world_from_ego is None
            else np.asarray(t_world_from_ego, dtype=np.float64).reshape(4, 4)
        )
        res = self._native.predict(
            images=dict(images),
            calibration=dict(calibration),
            inputs=inputs,
            stream={
                "id": stream_id or self.stream_id,
                "reset": bool(reset),
                "T_world_from_ego": pose,
            },
        )
        traj = np.asarray(res.trajectory, dtype=np.float32).reshape(-1, 6)
        controls = np.ascontiguousarray(traj[:, 4:6], dtype=np.float32)
        timing = {
            str(k): float(v)
            for k, v in (getattr(res, "timing_ms", None) or {}).items()
            if isinstance(v, (int, float))
        }
        return TenstorrentPrediction(
            trajectory=traj,
            controls=controls,
            meta=dict(getattr(res, "meta", None) or {}),
            timing_ms=timing,
        )

    def close(self) -> None:
        """Release the native Tenstorrent device when running on-chip."""
        if self._native is not None:
            self._native.close()
            self._native = None

    def __enter__(self) -> TenstorrentPolicy:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


__all__ = [
    "CAMERA_ORDER",
    "TenstorrentHttpClient",
    "TenstorrentPolicy",
    "TenstorrentPrediction",
]
