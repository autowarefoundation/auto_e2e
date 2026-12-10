# SPDX-License-Identifier: Apache-2.0
"""The host part of the AutoE2E head (torch fp32 from the checkpoint state dict; no upstream code needed):

- :func:`navigation`: the split navigation encoder (``map_encoder/semantic_raster_encoder.py`` on the 14-channel map
  raster, ``lightweight_route_encoder.py`` on the 2-channel route raster, ``sigmoid(route_gate)`` on the route
  branch; both rasters bilinearly resized 450 x 300 -> 300 x 200 first, validity-gated). It depends only on the rasters,
  so the runner computes it while the device runs the BEV frames;
- :func:`planner`: the GRU planner (``trajectory_planning/gru_planner.py``), 64 steps. Its deformable lookup samples
  the fused BEV at 8 points per step; the value projection is applied after the bilinear sample, which is exact
  (``W (sum w_i x_i) + b sum w_i``, the bias weighted by the in-bounds corner weights of zero padding);
- :func:`normalize_egomotion`: speed / 33, acceleration / 8 (``auto_e2e.py``).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

NAV = "Reactive_E2E.NavigationEncoder"
PLAN = "Reactive_E2E.TrajectoryPlanner"
BEV_H, BEV_W = 300, 200
_PLANNER_CACHE: "OrderedDict[int, Tuple[Any, PlannerWeights]]" = OrderedDict()
_PLANNER_CACHE_MAX = 4


def _np32(state: Dict[str, Any], key: str) -> np.ndarray:
    v = state[key]
    if hasattr(v, "detach"):
        v = v.detach().float().cpu().numpy()
    return np.ascontiguousarray(v, dtype=np.float32)


class PlannerWeights:
    """Contiguous float32 weights for :func:`planner`, pre-extracted and algebraically folded once per checkpoint.

    Folds the linear chain ``value_proj -> output_proj -> gru.weight_ih_l0`` and merges the per-step ``hidden``
    projections (``reference_point``, ``0.1 * sampling_offsets``, ``attention_weights``, ``gru.weight_hh_l0``) with
    ``ego_query`` folded into their bias (all folds computed in float64 and stored as contiguous float32)."""

    def __init__(self, state: Dict[str, Any]):
        p = PLAN
        ego_q = _np32(state, f"{p}.ego_query.weight").reshape(-1)
        self.w_ego = np.ascontiguousarray(_np32(state, f"{p}.ego_state_proj.weight").T)
        self.b_ego = _np32(state, f"{p}.ego_state_proj.bias").reshape(-1)
        self.w_vis = np.ascontiguousarray(_np32(state, f"{p}.visual_history_proj.weight").T)
        self.b_vis = _np32(state, f"{p}.visual_history_proj.bias").reshape(-1)

        w_ref = _np32(state, f"{p}.reference_point.weight").T
        b_ref = _np32(state, f"{p}.reference_point.bias").reshape(-1)
        w_off = _np32(state, f"{p}.sampling_offsets.weight").T
        b_off = _np32(state, f"{p}.sampling_offsets.bias").reshape(-1)
        w_att = _np32(state, f"{p}.attention_weights.weight").T
        b_att = _np32(state, f"{p}.attention_weights.bias").reshape(-1)

        w_val = _np32(state, f"{p}.value_proj.weight").T.astype(np.float64)
        b_val = _np32(state, f"{p}.value_proj.bias").reshape(-1).astype(np.float64)
        w_out = _np32(state, f"{p}.output_proj.weight").T.astype(np.float64)
        b_out = _np32(state, f"{p}.output_proj.bias").reshape(-1).astype(np.float64)
        w_ih = _np32(state, f"{p}.gru.weight_ih_l0").T.astype(np.float64)
        b_ih = _np32(state, f"{p}.gru.bias_ih_l0").reshape(-1).astype(np.float64)
        w_hh = _np32(state, f"{p}.gru.weight_hh_l0").T
        b_hh = _np32(state, f"{p}.gru.bias_hh_l0").reshape(-1)

        self.npts = int(b_att.shape[0])
        self.hidden_dim = int(self.b_ego.shape[0])
        w_q_all = np.concatenate([w_ref, w_off * np.float32(0.1), w_att], axis=1).astype(np.float64)
        b_q_all = np.concatenate([b_ref, b_off * np.float32(0.1), b_att]).astype(np.float64)
        b_q_eff = (ego_q.astype(np.float64) @ w_q_all + b_q_all).astype(np.float32)

        self.w_h_all = np.ascontiguousarray(np.concatenate([w_q_all.astype(np.float32), w_hh], axis=1))
        self.b_h_all = np.ascontiguousarray(np.concatenate([b_q_eff, b_hh]))

        w_vo = w_val @ w_out
        self.w_vo_ih = np.ascontiguousarray((w_vo @ w_ih).astype(np.float32))
        self.b_vo_ih = np.ascontiguousarray(((b_val @ w_out) @ w_ih).astype(np.float32))
        self.b_out_ih = np.ascontiguousarray((b_out @ w_ih + b_ih).astype(np.float32))

        self.w_ctl = np.ascontiguousarray(_np32(state, f"{p}.control_head.weight").T)
        self.b_ctl = _np32(state, f"{p}.control_head.bias").reshape(-1)


def _planner_weights(state: Union[Dict[str, Any], PlannerWeights]) -> PlannerWeights:
    if isinstance(state, PlannerWeights):
        return state
    key = id(state)
    sentinel = state[f"{PLAN}.ego_query.weight"]
    hit = _PLANNER_CACHE.get(key)
    if hit is not None and hit[0] is sentinel:
        _PLANNER_CACHE.move_to_end(key)
        return hit[1]
    pw = PlannerWeights(state)
    _PLANNER_CACHE[key] = (sentinel, pw)
    _PLANNER_CACHE.move_to_end(key)
    while len(_PLANNER_CACHE) > _PLANNER_CACHE_MAX:
        _PLANNER_CACHE.popitem(last=False)
    return pw


def _t(state, key):
    import torch

    v = state[key]
    return v.float() if hasattr(v, "float") else torch.as_tensor(np.asarray(v, np.float32))


def _groups(c: int) -> int:
    for g in (16, 8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


def normalize_egomotion(ego: np.ndarray) -> np.ndarray:
    """``[..., 256]`` (64 x [speed, accel, yaw rate, curvature]) -> speed / 33, accel / 8."""
    e = np.asarray(ego, np.float32).reshape(*np.shape(ego)[:-1], -1, 4).copy()
    e[..., 0] *= np.float32(1.0 / 33.0)
    e[..., 1] *= np.float32(1.0 / 8.0)
    return e.reshape(np.shape(ego))


def _semantic(state, x):
    import torch.nn.functional as F

    p = f"{NAV}.MapEncoder"

    def gn(t, k, c):
        return F.group_norm(t, _groups(c), _t(state, f"{k}.weight"), _t(state, f"{k}.bias"), 1e-5)

    def conv(t, k, **kw):
        return F.conv2d(t, _t(state, f"{k}.weight"), None, **kw)

    local = F.silu(gn(conv(x, f"{p}.stem.0", padding=2), f"{p}.stem.1", 96))
    d = conv(local, f"{p}.downsample.0", stride=2, padding=1, groups=96)
    d = F.silu(gn(conv(d, f"{p}.downsample.1"), f"{p}.downsample.2", 192))
    d = conv(d, f"{p}.downsample.4", stride=2, padding=1, groups=192)
    d = F.silu(gn(conv(d, f"{p}.downsample.5"), f"{p}.downsample.6", 192))
    ctx = gn(conv(d, f"{p}.output_projection.0"), f"{p}.output_projection.1", 256)
    ctx = F.interpolate(ctx, size=local.shape[-2:], mode="bilinear", align_corners=False)
    y = conv(local, f"{p}.local_projection") + ctx
    return F.silu(gn(y, f"{p}.output_norm.0", 256))


def _route(state, x):
    import torch.nn.functional as F

    p = f"{NAV}.RouteEncoder"

    def gn(t, k, c):
        return F.group_norm(t, _groups(c), _t(state, f"{k}.weight"), _t(state, f"{k}.bias"), 1e-5)

    def conv(t, k, **kw):
        return F.conv2d(t, _t(state, f"{k}.weight"), None, **kw)

    hid = _t(state, f"{p}.stem.3.weight").shape[0]
    stem = _t(state, f"{p}.stem.0.weight").shape[0]
    local = F.silu(gn(conv(x, f"{p}.stem.0", padding=1), f"{p}.stem.1", stem))
    local = F.silu(gn(conv(local, f"{p}.stem.3", padding=1), f"{p}.stem.4", hid))
    c = conv(local, f"{p}.context.0", stride=2, padding=1, groups=hid)
    c = F.silu(gn(conv(c, f"{p}.context.1"), f"{p}.context.2", hid))
    c = F.interpolate(c, size=local.shape[-2:], mode="bilinear", align_corners=False)
    return F.silu(gn(conv(local + c, f"{p}.output_projection.0"), f"{p}.output_projection.1", 256))


def navigation(state: Dict[str, Any], map_context: np.ndarray, route_mask: np.ndarray, map_valid: bool,
               route_valid: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Rasters ``[14, 450, 300]`` / ``[2, 450, 300]`` -> (navigation BEV, route contribution) ``[256, 300, 200]``."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        m = torch.as_tensor(np.asarray(map_context, np.float32))[None] * float(bool(map_valid))
        r = torch.as_tensor(np.asarray(route_mask, np.float32))[None] * float(bool(route_valid))
        size = (BEV_H, BEV_W)
        if m.shape[-2:] != size:
            m = F.interpolate(m, size=size, mode="bilinear", align_corners=False)
        if r.shape[-2:] != size:
            r = F.interpolate(r, size=size, mode="bilinear", align_corners=False)
        map_bev = _semantic(state, m)
        route_bev = _route(state, r)
        gate = torch.sigmoid(_t(state, f"{NAV}.route_gate")).view(1, -1, 1, 1)
        contrib = gate * route_bev
        return (map_bev + contrib)[0].numpy(), contrib[0].numpy()


def planner(state: Union[Dict[str, Any], PlannerWeights], fused_bev: np.ndarray, ego_normalized: np.ndarray,
            visual_history: Optional[np.ndarray] = None) -> np.ndarray:
    """Fused BEV ``[Q, 256]`` (rows ``r * 200 + c``; float32, or a torch bfloat16 tensor: only the sampled rows are
    converted) and the normalised ego history ``[256]`` -> controls ``[64, 2]`` (acceleration m/s^2, curvature 1/m)."""
    pw = _planner_weights(state)
    is_bf16 = False
    if hasattr(fused_bev, "detach") and str(getattr(fused_bev, "dtype", "")) == "torch.bfloat16":
        import torch

        bev_u16 = (fused_bev.detach().cpu().contiguous().view(torch.int16).numpy()
                   .view(np.uint16).reshape(BEV_H * BEV_W, 256))
        is_bf16 = True
    else:
        arr = (fused_bev.detach().float().cpu().numpy() if hasattr(fused_bev, "detach")
               else np.asarray(fused_bev, np.float32))
        bev_f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(BEV_H * BEV_W, 256)

    ego_v = np.asarray(ego_normalized, np.float32).reshape(-1)
    hidden = np.dot(ego_v, pw.w_ego)
    hidden += pw.b_ego
    if visual_history is None:
        hidden += pw.b_vis
    else:
        hidden += np.dot(np.asarray(visual_history, np.float32).reshape(-1), pw.w_vis)
        hidden += pw.b_vis

    npts = pw.npts
    hdim = pw.hidden_dim
    off_end = 2 + 2 * npts
    q_end = off_end + npts
    w_h_all, b_h_all = pw.w_h_all, pw.b_h_all
    w_vo_ih, b_vo_ih, b_out_ih = pw.w_vo_ih, pw.b_vo_ih, pw.b_out_ih

    hiddens = np.empty((64, hdim), np.float32)
    hp = np.empty(b_h_all.shape[0], np.float32)
    gi = np.empty(3 * hdim, np.float32)
    w_acc = np.empty(256, np.float32)
    rz = np.empty(2 * hdim, np.float32)
    ng = np.empty(hdim, np.float32)
    tmp = np.empty(hdim, np.float32)

    gh = hp[q_end:]
    gh_rz, gh_n = gh[:2 * hdim], gh[2 * hdim:]
    gi_rz, gi_n = gi[:2 * hdim], gi[2 * hdim:]
    rg, zg = rz[:hdim], rz[hdim:]

    dot = np.dot
    np_exp, np_tanh = np.exp, np.tanh
    np_add, np_mul, np_sub, np_neg, np_rec = np.add, np.multiply, np.subtract, np.negative, np.reciprocal
    m_exp, m_floor = math.exp, math.floor
    f1 = np.float32(1.0)
    f_w, f_h = float(BEV_W), float(BEV_H)

    for step in range(64):
        dot(hidden, w_h_all, out=hp)
        hp += b_h_all
        hl = hp[:q_end].tolist()
        rx = 1.0 / (1.0 + m_exp(-hl[0]))
        ry = 1.0 / (1.0 + m_exp(-hl[1]))
        lgs = hl[off_end:q_end]
        mx = max(lgs)
        ews = [m_exp(x - mx) for x in lgs]
        inv_s = 1.0 / sum(ews)

        idxs = []
        ws = []
        wb_sum = 0.0
        for p in range(npts):
            wp = ews[p] * inv_s
            lx = rx + hl[2 + 2 * p]
            if lx < 0.0:
                lx = 0.0
            elif lx > 1.0:
                lx = 1.0
            ly = ry + hl[3 + 2 * p]
            if ly < 0.0:
                ly = 0.0
            elif ly > 1.0:
                ly = 1.0
            px = lx * f_w - 0.5
            py = ly * f_h - 0.5
            x0 = m_floor(px)
            y0 = m_floor(py)
            fx = px - x0
            fy = py - y0
            wx0 = 1.0 - fx
            wy0 = wp * (1.0 - fy)
            wy1 = wp * fy
            x1 = x0 + 1
            y1 = y0 + 1
            if 0 <= y0 < BEV_H:
                r0 = y0 * BEV_W
                if 0 <= x0 < BEV_W:
                    w = wy0 * wx0
                    idxs.append(r0 + x0)
                    ws.append(w)
                    wb_sum += w
                if 0 <= x1 < BEV_W:
                    w = wy0 * fx
                    idxs.append(r0 + x1)
                    ws.append(w)
                    wb_sum += w
            if 0 <= y1 < BEV_H:
                r1 = y1 * BEV_W
                if 0 <= x0 < BEV_W:
                    w = wy1 * wx0
                    idxs.append(r1 + x0)
                    ws.append(w)
                    wb_sum += w
                if 0 <= x1 < BEV_W:
                    w = wy1 * fx
                    idxs.append(r1 + x1)
                    ws.append(w)
                    wb_sum += w

        k = len(idxs)
        if k:
            w_arr = np.fromiter(ws, np.float32, count=k)
            if is_bf16:
                rows = (bev_u16[idxs].astype(np.uint32) << 16).view(np.float32)
            else:
                rows = bev_f32[idxs]
            dot(w_arr, rows, out=w_acc)
            dot(w_acc, w_vo_ih, out=gi)
            gi += b_out_ih
            gi += np.float32(wb_sum) * b_vo_ih
        else:
            np.copyto(gi, b_out_ih)

        np_add(gi_rz, gh_rz, out=rz)
        np_neg(rz, out=rz)
        np_exp(rz, out=rz)
        rz += f1
        np_rec(rz, out=rz)
        np_mul(rg, gh_n, out=ng)
        ng += gi_n
        np_tanh(ng, out=ng)
        np_sub(f1, zg, out=tmp)
        tmp *= ng
        hidden *= zg
        hidden += tmp
        hiddens[step] = hidden

    return dot(hiddens, pw.w_ctl) + pw.b_ctl


def rollout(controls: np.ndarray, v0: float, dt: float = 0.1):
    """Upstream's semi-implicit unicycle rollout (``training/losses/control_rollout.py``, float32):
    ``v_k = max(0, v_{k-1} + a_k dt)``, heading = cumsum(v kappa dt), xy = cumsum(v (cos, sin)(heading) dt)
    -> (xy [64, 2], heading [64], speed [64])."""
    c = np.asarray(controls, np.float32).reshape(-1, 2)
    n = c.shape[0]
    v = np.empty(n, np.float32)
    dt32 = np.float32(dt)
    sp = np.float32(v0)
    zero = np.float32(0.0)
    a = c[:, 0]
    for k in range(n):
        sp = sp + a[k] * dt32
        if sp < zero:
            sp = zero
        v[k] = sp
    h = np.cumsum(v * c[:, 1] * dt32, dtype=np.float64).astype(np.float32)
    xy = np.empty((n, 2), np.float32)
    xy[:, 0] = np.cumsum(v * np.cos(h) * dt32, dtype=np.float64).astype(np.float32)
    xy[:, 1] = np.cumsum(v * np.sin(h) * dt32, dtype=np.float64).astype(np.float32)
    return xy, h, v
