"""AutoE2E model inputs from an ACS session.

The tensors are built by :mod:`sim_observation`, the input contract shared
with the AlpaSim plugin, so both simulators feed the model what the packed
training data holds. This module is the ACS half of it: ACS streams camera
frames as they are rendered and the ego pose of every simulation tick, and the
policy keeps them (``SessionState.frame_history`` and ``ego_trajectory``), so
the frames 500 ms apart are picked out of that stream here, decoded (through a
virtual view where a camera is drawn from F-theta frames) and cached, and the
ego poses are interpolated at the times the shared assembler asks for.

Everything is anchored at ``t0``, the time of the newest camera frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from carla_driver_interface.driver import SessionState
from carla_driver_interface.geometry import Pose, Trajectory
from reactive_training_contracts import (
    REACTIVE_BEVFORMER_FRAME_INTERVAL_US,
    REACTIVE_BEVFORMER_HISTORY_FRAMES,
)
from scipy.spatial.transform import Rotation
from sim_observation.observation import (
    CONTEXT_FRAMES,
    CURRENT_ROW,
    EGOMOTION_SPAN_US,
    FRAME_TIMESTAMP_TOLERANCE_US,
    HISTORY_SPAN_US,
    ObservationAssembler,
    as_rgb,
    egomotion_history,
    normalize,
    tile_from_image,
    to_tensor,
)
from sim_observation.rig import EgomotionRule, RigProfile

from .lens import VirtualView

__all__ = [
    "CONTEXT_FRAMES",
    "EGOMOTION_SPAN_US",
    "FRAME_TOLERANCE_US",
    "HISTORY_SPAN_US",
    "REACTIVE_BEVFORMER_FRAME_INTERVAL_US",
    "HistoryNotReady",
    "Observation",
    "ObservationBuilder",
    "egomotion_from_trajectory",
    "pick_history_frames",
    "pose_from_matrix",
    "pose_matrix",
]

FRAME_TOLERANCE_US = FRAME_TIMESTAMP_TOLERANCE_US
"""How far a picked frame may be from its 500 ms grid point (as in training)."""


class HistoryNotReady(RuntimeError):
    """The session does not hold enough frames or poses yet (still warming up)."""


@dataclass
class Observation:
    """Model inputs for one prediction, and the frame they are expressed in."""

    model_inputs: dict[str, Any]
    initial_speed_mps: float
    t0_us: int
    local_from_rig_t0: Pose


def pose_matrix(trajectory: Trajectory, timestamp_us: int) -> np.ndarray:
    """``local <- rig`` at ``timestamp_us``, interpolated from the ego poses."""
    pose = trajectory.interpolate(int(timestamp_us))
    if pose is None:
        raise HistoryNotReady(f"no ego pose at {timestamp_us} us")
    return pose.as_matrix()


def pose_from_matrix(matrix: np.ndarray) -> Pose:
    """A :class:`Pose` from a ``(4, 4)`` rigid transform."""
    return Pose.from_rotation(matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]))


def egomotion_from_trajectory(
    trajectory: Trajectory, t0_us: int, rule: EgomotionRule = EgomotionRule()
) -> np.ndarray:
    """The ``(64, 4)`` egomotion history ending one step before ``t0``.

    The finite differences of :func:`sim_observation.egomotion_history`, over
    the ego poses ACS streamed.
    """

    def pose_xy_yaw_at(time_us: int) -> tuple[float, float, float]:
        matrix = pose_matrix(trajectory, time_us)
        return (
            float(matrix[0, 3]),
            float(matrix[1, 3]),
            float(np.arctan2(matrix[1, 0], matrix[0, 0])),
        )

    return egomotion_history(pose_xy_yaw_at, t0_us, rule)


def pick_history_frames(frames: list[Any], t0_us: int) -> list[Any]:
    """The frames at ``t0 - 3.5 s, ..., t0 - 0.5 s, t0``, oldest first.

    Raises :class:`HistoryNotReady` when one of them has not been rendered yet.
    """
    if not frames:
        raise HistoryNotReady("no frames yet")
    times = np.array([frame.timestamp_us for frame in frames], dtype=np.int64)
    picked = []
    for k in range(REACTIVE_BEVFORMER_HISTORY_FRAMES, -1, -1):
        target = t0_us - k * REACTIVE_BEVFORMER_FRAME_INTERVAL_US
        index = int(np.argmin(np.abs(times - target)))
        if abs(int(times[index]) - target) > FRAME_TOLERANCE_US:
            raise HistoryNotReady(
                f"{frames[0].logical_id}: no frame within {FRAME_TOLERANCE_US} us of "
                f"{target} us (have {int(times[0])} to {int(times[-1])} us)"
            )
        picked.append(frames[index])
    return picked


class ObservationBuilder:
    """Builds AutoE2E inputs from the frames and poses an ACS session holds."""

    def __init__(self, profile: RigProfile, camera_slots: list[str], image_size: int,
                 front_image_size: int, views: dict[str, VirtualView] | None = None) -> None:
        self.assembler = ObservationAssembler(
            profile, camera_slots, image_size, front_image_size
        )
        self.profile = profile
        self.views = dict(views or {})
        self.cameras = self.assembler.cameras
        self.image_size = image_size
        self.front_image_size = front_image_size
        # Tiles already decoded, by (camera, frame time, size): a frame is used by up
        # to eight consecutive predictions, so it is decoded once.
        self._tiles: dict[tuple[str, int, int], torch.Tensor] = {}

    def sources(self, camera_id: str) -> list[str]:
        """The declared cameras whose frames make ``camera_id``'s view."""
        view = self.views.get(camera_id)
        return view.source_ids if view is not None else [camera_id]

    def _tile(self, camera_id: str, row: tuple[Any, ...], size: int) -> torch.Tensor:
        """One view's tile from a row of its sources' frames (one each)."""
        key = (camera_id, int(row[0].timestamp_us), size)
        tile = self._tiles.get(key)
        if tile is None:
            view = self.views.get(camera_id)
            if view is not None:
                images = [to_tensor(as_rgb(frame.image_bytes)) for frame in row]
                tile = normalize(view.render(images, (size, size)))
            else:
                tile = tile_from_image(row[0].image_bytes, size)
            self._tiles[key] = tile
        return tile

    def forget_before(self, timestamp_us: int) -> None:
        """Drop cached tiles of frames older than ``timestamp_us``."""
        for key in [k for k in self._tiles if k[1] < timestamp_us]:
            del self._tiles[key]

    def newest_common_time(self, session: SessionState) -> int:
        """``t0``: the newest instant every camera has a frame for."""
        newest = []
        for camera in self.cameras:
            for source in self.sources(camera.logical_id):
                frames = session.frame_history.get(source) or []
                if not frames:
                    raise HistoryNotReady(f"{source}: no frame yet")
                newest.append(frames[-1].timestamp_us)
        return int(min(newest))

    def build(self, session: SessionState) -> Observation:
        """The model inputs at the newest common camera time."""
        t0_us = self.newest_common_time(session)
        with session.lock:
            frames = {
                source: list(session.frame_history[source])
                for camera in self.cameras
                for source in self.sources(camera.logical_id)
            }
            trajectory = Trajectory(
                list(session.ego_trajectory.timestamps_us), list(session.ego_trajectory.poses)
            )
        rows_by_view = [
            list(zip(*(pick_history_frames(frames[source], t0_us)
                       for source in self.sources(c.logical_id))))
            for c in self.cameras
        ]
        ids = [c.logical_id for c in self.cameras]
        self.forget_before(t0_us - HISTORY_SPAN_US - FRAME_TOLERANCE_US)
        times = trajectory.timestamps_us
        needed_from = t0_us - max(EGOMOTION_SPAN_US, HISTORY_SPAN_US)
        if not times or int(times[0]) > needed_from or int(times[-1]) < t0_us:
            raise HistoryNotReady(
                f"ego poses cover {times[0] if times else None} to "
                f"{times[-1] if times else None} us; need {needed_from} to {t0_us} us"
            )
        row_times = [row[0].timestamp_us for row in rows_by_view[0]]

        local_from_rig_t0 = pose_matrix(trajectory, t0_us)
        local_from_rig_history = [pose_matrix(trajectory, t) for t in row_times[:CURRENT_ROW]]

        egomotion = egomotion_from_trajectory(trajectory, t0_us, self.profile.egomotion)
        assembled = self.assembler.assemble(
            lambda view, row, size: self._tile(ids[view], rows_by_view[view][row], size),
            local_from_rig_t0,
            local_from_rig_history,
            egomotion,
        )
        return Observation(
            model_inputs=assembled.model_inputs,
            initial_speed_mps=assembled.initial_speed_mps,
            t0_us=t0_us,
            local_from_rig_t0=pose_from_matrix(local_from_rig_t0),
        )
