# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Tenstorrent Blackhole AutoE2E backend plugin.

All tests run without Tenstorrent hardware or ``ttnn`` installed, verifying:
- exact numerical parity of the folded host GRU planner vs upstream ``GRUPlanner``,
- exact parity of the semi-implicit unicycle rollout vs ``integrate_controls_torch``,
- packed 1-tile-per-head ``tsa_fused_weights`` + lane-rotated 4-way softmax math,
- cell-major geometry parity (``cm_geometry`` vs ``cm_geometry_fast``),
- ``TenstorrentHttpClient`` HTTP contract against an in-process loopback server.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "plugins" / "tenstorrent"
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from model_components.trajectory_planning.gru_planner import GRUPlanner  # noqa: E402
from training.losses.control_rollout import integrate_controls_torch  # noqa: E402
from tt_autoe2e.client import CAMERA_ORDER, TenstorrentHttpClient  # noqa: E402
from tt_autoe2e.host import geometry as tt_geo  # noqa: E402
from tt_autoe2e.host import head as tt_head  # noqa: E402
from tt_autoe2e.tt.msda_tsa import LG_COLS, tsa_fused_weights  # noqa: E402


def test_folded_gru_planner_matches_upstream() -> None:
    """Folded host ``PlannerWeights`` matches upstream PyTorch ``GRUPlanner``."""
    torch.manual_seed(0)
    up = GRUPlanner(embed_dim=256, num_timesteps=64, num_signals=2, num_points=16).eval()

    rng = np.random.default_rng(42)
    bev = rng.standard_normal((1, 256, 300, 200)).astype(np.float32) * 0.25
    ego = rng.standard_normal((1, 256)).astype(np.float32) * 0.25
    vh = rng.standard_normal((1, 896)).astype(np.float32) * 0.1

    with torch.no_grad():
        ref = (
            up(
                torch.from_numpy(bev),
                torch.from_numpy(vh),
                torch.from_numpy(ego),
            )
            .reshape(64, 2)
            .numpy()
        )

    state = {
        f"{tt_head.PLAN}.{k}": v.detach().clone()
        for k, v in up.state_dict().items()
    }
    fused_rows = np.ascontiguousarray(bev[0].reshape(256, -1).T)
    got = tt_head.planner(state, fused_rows, ego[0], vh[0])

    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-5)


def test_rollout_matches_upstream_integrator() -> None:
    """Host unicycle rollout matches ``integrate_controls_torch``."""
    rng = np.random.default_rng(7)
    controls = rng.uniform(-1.5, 1.5, size=(64, 2)).astype(np.float32)
    controls[:, 1] *= 0.05
    v0 = 11.4

    xy_got, _, _ = tt_head.rollout(controls, v0, dt=0.1)
    xy_ref = (
        integrate_controls_torch(
            torch.from_numpy(controls)[None],
            initial_speed=torch.tensor([v0], dtype=torch.float32),
            dt=0.1,
        )[0][0]
        .numpy()
    )
    np.testing.assert_allclose(xy_got, xy_ref, rtol=1e-5, atol=1e-5)


def test_tsa_fused_weights_and_rotated_softmax() -> None:
    """1-tile-per-head packed TSA weights reproduce exact offsets and 4-way softmax."""
    rng = np.random.default_rng(11)
    hv, wv, heads, dim = 10, 8, 8, 256
    nq = hv * wv
    pos = rng.standard_normal((nq, dim)).astype(np.float32) * 0.5
    sa = SimpleNamespace(
        sampling_offsets=SimpleNamespace(
            weight=torch.from_numpy(
                rng.standard_normal((128, 512)).astype(np.float32) * 0.05
            ),
            bias=torch.from_numpy(
                rng.standard_normal(128).astype(np.float32) * 0.2
            ),
        ),
        attention_weights=SimpleNamespace(
            weight=torch.from_numpy(
                rng.standard_normal((64, 512)).astype(np.float32) * 0.05
            ),
            bias=torch.from_numpy(
                rng.standard_normal(64).astype(np.float32) * 0.2
            ),
        ),
    )

    wt, const_oa = tsa_fused_weights(
        sa, pos, E=dim, BEV_H=hv, BEV_W=wv, HEADS=heads
    )
    q = rng.standard_normal((nq, dim)).astype(np.float32) * 0.5
    pin = np.concatenate([q, q + pos], axis=-1)
    off_ref = (
        pin @ sa.sampling_offsets.weight.numpy().T
        + sa.sampling_offsets.bias.numpy()
    ).reshape(nq, heads, 8, 2)
    att_ref = (
        pin @ sa.attention_weights.weight.numpy().T
        + sa.attention_weights.bias.numpy()
    ).reshape(nq, heads, 2, 4)
    rr, cc = np.divmod(np.arange(nq), wv)
    off_ref[..., 0] = (off_ref[..., 0] + cc[:, None, None]) * 65536.0
    off_ref[..., 1] = (off_ref[..., 1] + rr[:, None, None]) * 65536.0

    tot = q @ wt + const_oa[:nq]
    ror1 = lambda v: np.roll(v, 1)  # noqa: E731
    max_off_err = 0.0
    max_sm_err = 0.0
    for j in range(heads):
        for idx in range(nq):
            for half in range(2):
                ev = np.zeros(8, dtype=np.float32)
                for qp in range(4):
                    p = half * 4 + qp
                    oc = j * 32 + half * 16 + 4 * qp
                    lc = j * 32 + half * 16 + LG_COLS[qp]
                    max_off_err = max(
                        max_off_err,
                        abs(float(tot[idx, oc] - off_ref[idx, j, p, 0])),
                        abs(float(tot[idx, oc + 1] - off_ref[idx, j, p, 1])),
                    )
                    ev[LG_COLS[qp] // 2] = tot[idx, lc]
                lg_rot = ror1(ev)
                m2 = np.maximum(lg_rot, ror1(ror1(lg_rot)))
                m4 = np.maximum(m2, ror1(ror1(ror1(ror1(m2)))))
                e = np.exp(lg_rot - m4)
                e2 = e + ror1(ror1(e))
                s4 = e2 + ror1(ror1(ror1(ror1(e2))))
                sm_got = 0.5 * e / s4
                lref = att_ref[idx, j, half]
                eref = np.exp(lref - lref.max())
                sm_ref = 0.5 * eref / eref.sum()
                max_sm_err = max(
                    max_sm_err, float(np.abs(sm_got[0::2] - sm_ref).max())
                )

    assert max_off_err < 1.0
    assert max_sm_err < 1e-6


def test_cm_geometry_fast_matches_reference() -> None:
    """``cm_geometry_fast`` matches ``cm_geometry`` bit-for-bit on a synthetic rig."""
    calib_path = PLUGIN_ROOT / "tt_autoe2e" / "calib" / "synthetic_rig.json"
    rig = json.loads(calib_path.read_text())["cameras"]
    proj_mats = []
    for name in CAMERA_ORDER:
        cam = rig[name]
        k_mat = np.asarray(cam["intrinsics"], dtype=np.float64)
        t_ref_cam = np.asarray(cam["T_ref_from_camera"], dtype=np.float64)
        t_cam_ref = np.linalg.inv(t_ref_cam)
        proj_mats.append((k_mat @ t_cam_ref[:3]).astype(np.float32))
    p_all = np.stack(proj_mats, axis=0)

    ref = tt_geo.cm_geometry(p_all, 512)
    got = tt_geo.cm_geometry_fast(p_all, 512)
    # Slot assignments, camera counts, and observation masks must match exactly;
    # Q16.16 fixed-point anchors (scaled by 2^23) allow <= 2 ULP float32 rounding
    # between the C++ helper and PyTorch BLAS einsum.
    np.testing.assert_array_equal(got.table[:, 16:], ref.table[:, 16:])
    np.testing.assert_array_equal(got.observed, ref.observed)
    assert got.visible_rows == ref.visible_rows
    max_q16_diff = int(
        np.max(
            np.abs(
                got.table[:, :16].astype(np.int64)
                - ref.table[:, :16].astype(np.int64)
            )
        )
    )
    assert max_q16_diff <= 2


def test_http_client_round_trip() -> None:
    """``TenstorrentHttpClient`` speaks the ``/health``, ``/info``, ``/predict`` contract."""
    seen: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/info":
                self._send(200, {"model": "auto_e2e-p150", "status": "ok"})
            else:
                self._send(404, {"detail": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append(body)
            if body["stream"]["id"] == "fail":
                self._send(500, {"detail": "simulated failure"})
                return
            traj = np.zeros((64, 6), dtype=np.float32)
            traj[:, 0] = np.arange(1, 65, dtype=np.float32) * 0.5
            traj[:, 4] = 0.25
            traj[:, 5] = -0.01
            self._send(
                200,
                {
                    "model": "auto_e2e-p150",
                    "trajectory": traj.tolist(),
                    "meta": {
                        "stream_id": body["stream"]["id"],
                        "reset": body["stream"]["reset"],
                        "history_steps": 0 if body["stream"]["reset"] else 1,
                    },
                    "timing_ms": {"device": 472.1, "total": 489.8},
                },
            )

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        client = TenstorrentHttpClient(f"http://127.0.0.1:{port}", stream_id="s1")
        assert client.health()["status"] == "ok"
        assert client.info()["model"] == "auto_e2e-p150"

        imgs = {
            name: np.zeros((64, 64, 3), dtype=np.uint8) for name in CAMERA_ORDER
        }
        ego = np.zeros((64, 4), dtype=np.float32)
        pred = client.predict(
            images=imgs,
            calibration={"preset": "synthetic_rig"},
            egomotion_history=ego,
            map_context=np.zeros((14, 450, 300), dtype=np.float32),
            route_mask=np.zeros((2, 450, 300), dtype=np.float32),
            reset=True,
        )
        assert pred.trajectory.shape == (64, 6)
        assert pred.controls.shape == (64, 2)
        np.testing.assert_allclose(pred.controls[:, 0], 0.25)
        np.testing.assert_allclose(pred.controls[:, 1], -0.01)
        assert pred.meta["history_steps"] == 0
        assert pred.timing_ms["device"] == pytest.approx(472.1)
        assert len(seen[-1]["images"]) == 6
        assert [c["camera"] for c in seen[-1]["images"]] == list(CAMERA_ORDER)

        with pytest.raises(RuntimeError, match="HTTP 500"):
            client.predict(
                images=imgs,
                calibration={"preset": "synthetic_rig"},
                egomotion_history=ego,
                stream_id="fail",
            )
    finally:
        srv.shutdown()
        srv.server_close()
