# SPDX-License-Identifier: Apache-2.0
"""AutoE2E as captured traces on one p150 (ttaw ``TraceRunner``), stateful like upstream's camera-FPN cache.

State: a ring of the FPN pyramids (4 levels, 6 views) of the last 7 frames on the 500 ms grid, slot 0 the oldest.
Variants:

- ``push``: the image branch on ``cams`` (6 x 512 px) and the ring shifted by one with the new pyramid in slot 6 (the
  prime of a stream: its 7 history frames, oldest first);
- ``step``: the image branch on ``cams`` and on the 1024 px ``front``; the 8 BEV frames (ring slots 0-6 with
  geometry 0-6, the new pyramid with geometry 7); the front fusion; T8; the map fusion with ``nav`` (the host
  navigation BEV); the ring shifted with the new pyramid. Output: the fused BEV ``[Q, 256]``.

Per-step inputs written by the host before a replay: ``cams`` / ``front`` (the backbone input, ``tt.image.
backbone_input``, bf16 ROW_MAJOR), the geometry of the 8 frames and of the front (``host.geometry``), ``nav``.
Streams (the KITScenes evaluator's 5 lanes, or several sensors): the ring has ``banks`` copies, switched with
:meth:`AutoE2EDevice.select`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..host.geometry import FAR, FRONT_CAP, K_CAMS, R_CAP, CmGeometry, FrameGeometry, level_sizes, use_front_cm
from ..reference.port_form import E, Q
from ..ttaw.ops.conv import FeatureMap
from ..ttaw.tensors import HostStaging
from ..ttaw.trace import TraceRunner, pack_outputs
from .encoder import TtBevEncoder
from .fusion import TtFrontFusion, TtMapFusion
from .image import TtImageBranch, state_dict_of
from .t8 import TtT8

SIZES = level_sizes(512)
DEVICE_DEFAULTS = {"trace_region_size": 768 << 20, "l1_small_size": 32768, "num_command_queues": 2}


def _geo_names(tag: str, k_cams: int) -> List[str]:
    return [f"{tag}.sca_index", f"{tag}.base", f"{tag}.seg", f"{tag}.scale", f"{tag}.observed"] + \
        [f"{tag}.gather{i}" for i in range(k_cams)]


def geometry_inputs(tag: str, geo) -> Dict[str, np.ndarray]:
    """Host arrays of one frame's geometry under the runner's input names."""
    if isinstance(geo, CmGeometry):
        return {f"{tag}.table": geo.table.reshape(1, 1, Q, 32)}   # observed: from the table's count on the device
    r = geo.base.shape[0]
    out = {f"{tag}.sca_index": geo.sca_index.astype(np.uint32),
           f"{tag}.base": geo.base.reshape(1, 1, r, -1).astype(np.float32),
           f"{tag}.seg": geo.seg.astype(np.uint32),
           f"{tag}.scale": geo.scale.reshape(1, 1, Q, 1).astype(np.float32),
           f"{tag}.observed": geo.observed.reshape(1, 1, Q, 1).astype(np.float32)}
    for i in range(geo.gather.shape[0]):
        out[f"{tag}.gather{i}"] = geo.gather[i:i + 1].astype(np.uint32)
    return out


class AutoE2EDevice:
    def __init__(self, device: Any, tree: Any, *, banks: int = 0):
        import ttnn

        import os

        from ..ttaw.device import open_info

        self.device = device
        state = state_dict_of(tree)
        self.img_s2d = os.environ.get("AE_IMG_S2D", "1") != "0"
        self.fast_reset = os.environ.get("AE_FAST_RESET", "1") != "0"
        self.cm_tbl_rm = os.environ.get("AE_CM_TBL_RM", "1") != "0"
        self.use_2cq = (open_info(device).get("num_command_queues", 1) >= 2
                        and os.environ.get("AE_2CQ", "1") != "0")
        self._ev_bev_done = None
        self._ev_stepb_done = None
        self.img = TtImageBranch(state, stem_s2d=self.img_s2d)
        self.enc = TtBevEncoder(device, tree)
        self.front = TtFrontFusion(device, tree)
        self.t8 = TtT8(state)
        self.mfuse = TtMapFusion(device, state)
        self.banks = int(banks)
        R = self.runner = TraceRunner(device, num_command_queues=1, name="autoe2e")
        RM, TL = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        # images as one row per image row (a 3-byte row per pixel is a slow host -> device copy: 39 ms for the 6
        # views), reshaped to pixel rows on the device; nav row-major, tilized on the device
        R.add_input("cams", shape=(1, 1, 6 * 512, 512 * 3), dtype="bfloat16", layout=RM)
        R.add_input("front", shape=(1, 1, 1024, 1024 * 3), dtype="bfloat16", layout=RM)
        R.add_input("nav", shape=(1, 1, Q, E), dtype="bfloat16", layout=RM)
        # Persistent zero-copy host staging buffers (eliminates per-frame from_torch allocations and fp32->bf16 casts)
        self._cams_stage: Optional[HostStaging] = HostStaging((1, 1, 6 * 512, 512 * 3), "bfloat16")
        self._front_stage: Optional[HostStaging] = HostStaging((1, 1, 1024, 1024 * 3), "bfloat16")
        self._nav_stage: Optional[HostStaging] = HostStaging((1, 1, Q, E), "bfloat16")
        self._tbl_stages: Dict[str, HostStaging] = {}
        # one tile read back by the variants whose results stay on the device (push, step_a)
        R.add_input("ok", np.zeros((1, 1, 32, 32), np.float32), dtype="float32", layout=TL)
        self.cm = self.enc.cm
        for k in range(8):
            if self.cm:
                self._add_cm_geometry(f"f{k}")
            else:
                self._add_geometry(f"f{k}", R_CAP, K_CAMS, 6)
        if use_front_cm():
            self._add_cm_geometry("front")
        else:
            self._add_geometry("front", FRONT_CAP, 1, 1)
        for s in range(7):
            for lv, (h, w) in enumerate(SIZES):
                R.add_state(self._ring(s, lv), shape=(1, 1, 6 * h * w, E), dtype="bfloat16", layout=TL,
                            banks=self.banks)
        # the step in two traces: step_a (images, the 8 BEV frames, the front fusion, T8 -> state image_bev) and
        # step_b (the map fusion with nav): the host computes the navigation BEV while step_a runs. Split form
        # (default; AE_SPLIT_STEP=0: one step_a): step_a as step_img (the image branch -> states cur / ffront) and
        # step_bev (the frames -> image_bev), so the image branch runs while the host still computes the geometry
        R.add_state("image_bev", shape=(1, 1, Q, E), dtype="bfloat16", layout=TL)
        self.split = os.environ.get("AE_SPLIT_STEP", "1") != "0"
        R.add_variant("push", self._push)
        if self.fast_reset:
            R.add_variant("push_repeat7", self._push_repeat7)
        if self.split:
            for lv, (h, w) in enumerate(SIZES):
                R.add_state(f"cur.l{lv}", shape=(1, 1, 6 * h * w, E), dtype="bfloat16", layout=TL)
            for lv, (h, w) in enumerate(level_sizes(1024)):
                R.add_state(f"ffront.l{lv}", shape=(1, 1, h * w, E), dtype="bfloat16", layout=TL)
            R.add_variant("step_img", self._step_img)
            R.add_variant("step_bev", self._step_bev)
        else:
            R.add_variant("step_a", self._step_a)
        R.add_variant("step_b", self._step_b)

    # ------------------------------------------------------------------ registration
    @staticmethod
    def _ring(s: int, lv: int) -> str:
        return f"ring{s}.l{lv}"

    def _add_geometry(self, tag: str, cap: int, k_cams: int, ncam: int) -> None:
        import ttnn

        R = self.runner
        RM, TL = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        seg = np.zeros((1, 1, 1, 16), np.uint32)
        seg[0, 0, 0, :8] = cap // 32
        R.add_input(f"{tag}.sca_index", np.full((1, cap), Q, np.uint32), dtype="uint32", layout=RM)
        R.add_input(f"{tag}.base", np.full((1, 1, cap, 64), FAR, np.float32), dtype="float32", layout=TL)
        R.add_input(f"{tag}.seg", seg, dtype="uint32", layout=RM)
        R.add_input(f"{tag}.scale", np.ones((1, 1, Q, 1), np.float32), dtype="float32", layout=TL)
        R.add_input(f"{tag}.observed", np.zeros((1, 1, Q, 1), np.float32), dtype="bfloat16", layout=TL)
        for i in range(k_cams):
            R.add_input(f"{tag}.gather{i}", np.full((1, Q), cap, np.uint32), dtype="uint32", layout=RM)
        self._ncam = getattr(self, "_ncam", {})
        self._ncam[tag] = (ncam, k_cams)

    def _add_cm_geometry(self, tag: str) -> None:
        import ttnn

        table = np.zeros((1, 1, Q, 32), np.int32)
        table[..., 16:18] = -1
        layout = ttnn.ROW_MAJOR_LAYOUT if self.cm_tbl_rm else ttnn.TILE_LAYOUT
        self.runner.add_input(f"{tag}.table", table, dtype="int32", layout=layout)
        if self.cm_tbl_rm:
            self._tbl_stages[tag] = HostStaging((1, 1, Q, 32), "int32")
        self._ncam = getattr(self, "_ncam", {})
        self._ncam[tag] = None

    def _geo_own(self, ctx, tag: str):
        """Return ``(geo_dict, tmp_tile_or_None)``. When ``self.cm_tbl_rm``, tilizes the RM table on device (0.16 ms)."""
        import ttnn

        if self._ncam[tag] is None:
            raw = ctx[f"{tag}.table"]
            if self.cm_tbl_rm and raw.layout != ttnn.TILE_LAYOUT:
                tl = ttnn.to_layout(raw, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                return {"table": tl}, tl
            return {"table": raw}, None
        ncam, k = self._ncam[tag]
        return {"sca_index": ctx[f"{tag}.sca_index"], "base": ctx[f"{tag}.base"], "seg": ctx[f"{tag}.seg"],
                "scale": ctx[f"{tag}.scale"], "observed": ctx[f"{tag}.observed"],
                "gather": [ctx[f"{tag}.gather{i}"] for i in range(k)], "nseg": ncam}, None

    def _geo(self, ctx, tag: str) -> Dict[str, Any]:
        g, _ = self._geo_own(ctx, tag)
        return g

    # ------------------------------------------------------------------ traced functions
    def _pyramid(self, x, n, size) -> List[Any]:
        import ttnn

        if self.img_s2d and tuple(int(s) for s in x.shape) == (1, 1, n * size, size * 3):
            from .image import img_s2d_tile

            px = img_s2d_tile(x, n, size, size)
            outs = self.img(FeatureMap(px, n, size // 2, size // 2, 32))
            ttnn.deallocate(px)
        else:
            shape = (1, 1, n * size * size, 3)
            px = x if tuple(x.shape) == shape else ttnn.reshape(x, shape)   # image rows -> pixel rows (a copy)
            outs = self.img(FeatureMap(px, n, size, size, 3))
            if px is not x:
                ttnn.deallocate(px)
        res = []
        for o in outs:
            shape = (1, 1, n * o.height * o.width, E)
            res.append(o.tensor if tuple(o.tensor.shape) == shape else ttnn.reshape(o.tensor, shape))
        return res

    def _shift(self, ctx, new: Sequence[Any]) -> None:
        for s in range(6):
            for lv in range(4):
                ctx.write_state(self._ring(s, lv), ctx[self._ring(s + 1, lv)])
        for lv in range(4):
            ctx.write_state(self._ring(6, lv), new[lv])

    def _push(self, ctx):
        import ttnn

        fpn = self._pyramid(ctx["cams"], 6, 512)
        self._shift(ctx, fpn)
        for t in fpn:
            ttnn.deallocate(t)
        return pack_outputs({"ok": ctx["ok"]}, dtype="float32")   # a dummy output (the ring is the result)

    def _push_repeat7(self, ctx):
        import ttnn

        fpn = self._pyramid(ctx["cams"], 6, 512)
        for s in range(7):
            for lv in range(4):
                ctx.write_state(self._ring(s, lv), fpn[lv])
        for t in fpn:
            ttnn.deallocate(t)
        return pack_outputs({"ok": ctx["ok"]}, dtype="float32")   # a dummy output (the ring is the result)

    def _step_a(self, ctx):
        import ttnn

        fpn = self._pyramid(ctx["cams"], 6, 512)
        ffront = self._pyramid(ctx["front"], 1, 1024)
        bevs = []
        for s in range(7):
            gs, ts = self._geo_own(ctx, f"f{s}")
            bevs.append(self.enc.frame([ctx[self._ring(s, lv)] for lv in range(4)], gs))
            if ts is not None:
                ttnn.deallocate(ts)
        g7, t7 = self._geo_own(ctx, "f7")
        cur = self.enc.frame(fpn, g7)
        if t7 is not None:
            ttnn.deallocate(t7)
        gf, tf = self._geo_own(ctx, "front")
        curf = self.front(cur, ffront, gf)
        if tf is not None:
            ttnn.deallocate(tf)
        ttnn.deallocate(cur)
        for t in ffront:
            ttnn.deallocate(t)
        image_bev = self.t8(bevs + [curf])
        for t in bevs + [curf]:
            ttnn.deallocate(t)
        ctx.write_state("image_bev", image_bev)
        ttnn.deallocate(image_bev)
        self._shift(ctx, fpn)
        for t in fpn:
            ttnn.deallocate(t)
        return pack_outputs({"ok": ctx["ok"]}, dtype="float32")   # a dummy output (the state is the result)

    def _step_img(self, ctx):
        import ttnn

        fpn = self._pyramid(ctx["cams"], 6, 512)
        ffront = self._pyramid(ctx["front"], 1, 1024)
        for lv in range(4):
            ctx.write_state(f"cur.l{lv}", fpn[lv])
            ctx.write_state(f"ffront.l{lv}", ffront[lv])
        for t in fpn + ffront:
            ttnn.deallocate(t)
        return pack_outputs({"ok": ctx["ok"]}, dtype="float32")   # a dummy output (the states are the result)

    def _step_bev(self, ctx):
        import ttnn

        fpn = [ctx[f"cur.l{lv}"] for lv in range(4)]
        ffront = [ctx[f"ffront.l{lv}"] for lv in range(4)]
        bevs = []
        for s in range(7):
            gs, ts = self._geo_own(ctx, f"f{s}")
            bevs.append(self.enc.frame([ctx[self._ring(s, lv)] for lv in range(4)], gs))
            if ts is not None:
                ttnn.deallocate(ts)
        g7, t7 = self._geo_own(ctx, "f7")
        cur = self.enc.frame(fpn, g7)
        if t7 is not None:
            ttnn.deallocate(t7)
        gf, tf = self._geo_own(ctx, "front")
        curf = self.front(cur, ffront, gf)
        if tf is not None:
            ttnn.deallocate(tf)
        ttnn.deallocate(cur)
        image_bev = self.t8(bevs + [curf])
        for t in bevs + [curf]:
            ttnn.deallocate(t)
        ctx.write_state("image_bev", image_bev)
        ttnn.deallocate(image_bev)
        self._shift(ctx, fpn)
        return pack_outputs({"ok": ctx["ok"]}, dtype="float32")   # a dummy output (the state is the result)

    def _step_b(self, ctx):
        import ttnn

        nav = ttnn.to_layout(ctx["nav"], ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        fused = self.mfuse(ctx["image_bev"], nav)
        ttnn.deallocate(nav)
        return pack_outputs({"fused": fused}, dtype="bfloat16")   # the fused BEV is bf16: the same values, half the read

    # ------------------------------------------------------------------ host API
    def capture(self) -> None:
        import ttnn

        self.runner.capture()
        if self.use_2cq:
            ev = ttnn.record_event(self.device, 0)
            self._ev_bev_done = ev
            self._ev_stepb_done = ev

    def select(self, bank: int, previous: Optional[int] = None) -> None:
        """Switch the ring to stream ``bank`` (saving the current ring into ``previous`` first)."""
        for s in range(7):
            for lv in range(4):
                if previous is not None:
                    self.runner.save_state(self._ring(s, lv), previous)
                self.runner.load_state(self._ring(s, lv), bank)

    def _pack_img(self, val: Any, shape: tuple) -> Any:
        import ttnn

        if isinstance(val, ttnn.Tensor):
            return val
        return val.reshape(shape)

    def _pack_geo(self, tag: str, geo: Any) -> Dict[str, Any]:
        if isinstance(geo, CmGeometry) and tag in self._tbl_stages:
            st = self._tbl_stages[tag]
            np.copyto(st.view.reshape(Q, 32), geo.table.reshape(Q, 32))
            return {f"{tag}.table": st.tensor if st.zero_copy else st.write(geo.table.reshape(1, 1, Q, 32))}
        return geometry_inputs(tag, geo)

    def push(self, cams_input: Any) -> None:
        """``cams_input`` [6, 512, 512, 3] float32 or pre-staged ttnn host tensor into the ring."""
        self.runner("push", inputs={"cams": self._pack_img(cams_input, (1, 1, 6 * 512, 512 * 3))})

    def prime_repeat(self, cams_input: Any) -> None:
        """Fill all 7 ring slots with one image-branch pass on ``cams_input`` (or 7 ``push`` calls if AE_FAST_RESET=0)."""
        if self.fast_reset:
            self.runner("push_repeat7", inputs={"cams": self._pack_img(cams_input, (1, 1, 6 * 512, 512 * 3))})
            return
        for _ in range(7):
            self.push(cams_input)

    def step(self, cams_input: Any, front_input: Any, geos: Sequence[Any],
             geo_front: FrameGeometry, nav_rows: Any) -> np.ndarray:
        """One step -> the fused BEV ``[Q, 256]`` float32 (for the host planner). ``nav_rows`` ``[Q, 256]``: numpy, or a
        torch bf16 tensor (no conversion on this thread: ``api`` converts it on its host pool)."""
        self.step_begin(cams_input, front_input, geos, geo_front)
        return self.step_end(nav_rows)

    def step_begin(self, cams_input: Any, front_input: Any, geos: Sequence[Any],
                   geo_front: FrameGeometry) -> None:
        """Upload the frame and start step_a (non-blocking): the host is free until :meth:`step_end`."""
        if self.split:
            self.step_images(cams_input, front_input)
            self.step_frames(geos, geo_front)
            return
        inputs = {"cams": self._pack_img(cams_input, (1, 1, 6 * 512, 512 * 3)),
                  "front": self._pack_img(front_input, (1, 1, 1024, 1024 * 3))}
        for k, g in enumerate(geos):
            inputs.update(self._pack_geo(f"f{k}", g))
        inputs.update(self._pack_geo("front", geo_front))
        self.runner.run("step_a", inputs=inputs)

    def step_images(self, cams_input: Any, front_input: Any) -> None:
        """Split form: upload the images and start the image branch (non-blocking; the geometry is not needed yet)."""
        self.runner.run("step_img", inputs={"cams": self._pack_img(cams_input, (1, 1, 6 * 512, 512 * 3)),
                                            "front": self._pack_img(front_input, (1, 1, 1024, 1024 * 3))})

    def step_frames(self, geos: Sequence[Any], geo_front: FrameGeometry) -> None:
        """Split form: upload the geometry and start the 8 BEV frames, the front fusion and T8 (non-blocking).
        With 2 CQs, uploads geometry tables on CQ1 in parallel with ``step_img`` running on CQ0."""
        inputs = {}
        for k, g in enumerate(geos):
            inputs.update(self._pack_geo(f"f{k}", g))
        inputs.update(self._pack_geo("front", geo_front))
        if self.use_2cq:
            import ttnn
            from ..ttaw.trace import CQ_COMPUTE, CQ_INPUT

            R = self.runner
            trace = R._trace_for("step_bev")
            uploads = R._collect_uploads(inputs, None)
            if self._ev_bev_done is not None:
                ttnn.wait_for_event(CQ_INPUT, self._ev_bev_done)
            for slot, host, _ in uploads:
                ttnn.copy_host_to_device_tensor(host, slot.buffers[0], cq_id=CQ_INPUT)
            ev_tbl = ttnn.record_event(self.device, CQ_INPUT)
            ttnn.wait_for_event(CQ_COMPUTE, ev_tbl)
            R._execute(trace)
            self._ev_bev_done = ttnn.record_event(self.device, CQ_COMPUTE)
            return
        self.runner.run("step_bev", inputs=inputs)

    def step_end(self, nav_rows: Any, *, bf16: bool = False) -> Any:
        """The map fusion with the navigation BEV ``[Q, 256]`` (numpy, torch bf16, or pre-staged host tensor) ->
        the fused BEV ``[Q, 256]``: float32 numpy, or with ``bf16`` a zero-copy torch bfloat16 view of the host
        readback buffer (valid until the next ``step_end``). With 2 CQs, uploads ``nav`` on CQ1 while ``step_bev``
        is still running on CQ0."""
        import ttnn

        nav_in = nav_rows if isinstance(nav_rows, ttnn.Tensor) else nav_rows.reshape(1, 1, Q, E)
        R = self.runner
        if self.use_2cq:
            from ..ttaw.trace import CQ_COMPUTE, CQ_INPUT

            trace = R._trace_for("step_b")
            uploads = R._collect_uploads({"nav": nav_in}, None)
            if self._ev_stepb_done is not None:
                ttnn.wait_for_event(CQ_INPUT, self._ev_stepb_done)
            for slot, host, _ in uploads:
                ttnn.copy_host_to_device_tensor(host, slot.buffers[0], cq_id=CQ_INPUT)
            ev_nav = ttnn.record_event(self.device, CQ_INPUT)
            ttnn.wait_for_event(CQ_COMPUTE, ev_nav)
            R._execute(trace)
            self._ev_stepb_done = ttnn.record_event(self.device, CQ_COMPUTE)
            if not bf16:
                out = R.read("step_b")
                return np.asarray(out["fused"], np.float32).reshape(Q, E)
        else:
            if not bf16:
                out = R("step_b", inputs={"nav": nav_in})
                return np.asarray(out["fused"], np.float32).reshape(Q, E)
            R.run("step_b", inputs={"nav": nav_in})

        import torch

        trace = R._trace_for("step_b", R._last_phase["step_b"])
        if trace.host_buffers is None:
            trace.host_buffers = [ttnn.allocate_tensor_on_host(t.spec, self.device) for _, t, _ in trace.leaves]
        (_, tensor, layout), host = trace.leaves[0], trace.host_buffers[0]
        ttnn.copy_device_to_host_tensor(tensor, host, blocking=True)
        # Zero-copy writable bf16 view over the persistent RM host buffer (eliminates 8 ms / 30 MB CPU copy!)
        assert layout is not None
        e0 = layout.entries[0]
        if len(layout.entries) == 1 and e0.pitch == 0 and e0.offset == 0 and e0.numel == Q * E:
            try:
                shard = host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
                raw = torch.from_dlpack(shard)
                if raw.numel() >= Q * E * 2:
                    return raw[:Q * E * 2].view(torch.bfloat16).reshape(Q, E)
            except Exception:  # noqa: BLE001 - fall back to to_torch copy if dlpack bridge is absent
                pass
        flat = ttnn.to_torch(host).reshape(-1)
        bits = layout.unpack(flat.view(torch.int16).numpy())["fused"]
        return torch.from_numpy(np.ascontiguousarray(bits).reshape(Q, E)).view(torch.bfloat16)

    def release(self) -> None:
        self._ev_bev_done = None
        self._ev_stepb_done = None
        self._cams_stage = None
        self._front_stage = None
        self._nav_stage = None
        self._tbl_stages.clear()
        self.runner.release()
