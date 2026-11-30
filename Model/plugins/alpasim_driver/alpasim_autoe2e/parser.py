"""Turns AlpaSim ``PredictionInput`` into AutoE2E model inputs.

The tensors are built by :mod:`sim_observation`, the input contract shared
with the CARLA plugin, so both simulators feed the model what the packed
training data holds (``data_parsing/pre_extracted.py`` and
``data_parsing/kit_scenes``). This module is the AlpaSim half of it: AlpaSim
hands over a window of ``CONTEXT_FRAMES`` frames per camera and the ego pose
history, and the parser checks that window, turns it into rows and interpolates
the poses the shared assembler asks for.

``map_context`` and ``route_mask`` come from the scene's HD map and the route
AlpaSim sends, drawn as in nuPlan training (:mod:`.scene_map`). Without a map
the model runs on its camera-only track (``map_valid = route_valid = False``).

Everything is anchored at ``t0``, the timestamp of the newest camera frame; the
driver reports the same ``t0`` back to AlpaSim with the prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from alpasim_driver.models.base import ModelInputValidationError, PredictionInput
from alpasim_utils.geometry import Pose, Trajectory
from reactive_training_contracts import REACTIVE_BEVFORMER_FRAME_INTERVAL_US
from sim_observation.observation import (
    CONTEXT_FRAMES,
    CURRENT_ROW,
    EGOMOTION_SPAN_US,
    FRAME_TIMESTAMP_TOLERANCE_US,
    NavigationInputs,
    ObservationAssembler,
    egomotion_history,
    history_projections,
    tile_from_image,
)

from .config import EgomotionRule, RigProfile
from .scene_map import SceneMaps

__all__ = [
    "CONTEXT_FRAMES",
    "TRAVELLED_PATH_M",
    "AlpasimStreamParser",
    "ParsedObservation",
    "egomotion_from_poses",
    "history_projections",
    "pose_trajectory",
    "route_in_local",
    "travelled_path",
]

# The shared tolerance, under the name this module has always used for it.
_FRAME_TIMESTAMP_TOLERANCE_US = FRAME_TIMESTAMP_TOLERANCE_US


@dataclass
class ParsedObservation:
    """Model inputs for one prediction plus the frame they are expressed in."""

    model_inputs: dict[str, Any]
    initial_speed_mps: float
    t0_us: int
    pose_local_to_rig_t0: Pose


def pose_trajectory(ego_pose_history: list[Any]) -> Trajectory:
    """Convert AlpaSim ``PoseAtTime`` messages (local frame) into a trajectory."""
    poses = sorted(ego_pose_history, key=lambda p: p.timestamp_us)
    quaternions = np.array(
        [[p.pose.quat.x, p.pose.quat.y, p.pose.quat.z, p.pose.quat.w] for p in poses],
        dtype=np.float64,
    )
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    return Trajectory(
        np.array([p.timestamp_us for p in poses], dtype=np.uint64),
        np.array(
            [[p.pose.vec.x, p.pose.vec.y, p.pose.vec.z] for p in poses],
            dtype=np.float32,
        ),
        quaternions.astype(np.float32),
    )


def egomotion_from_poses(
    trajectory: Trajectory, t0_us: int, rule: EgomotionRule = EgomotionRule()
) -> np.ndarray:
    """The ``(64, 4)`` egomotion history ending one step before ``t0``.

    The finite differences of :func:`sim_observation.egomotion_history`, over
    an AlpaSim trajectory.
    """

    def pose_xy_yaw_at(time_us: int) -> tuple[float, float, float]:
        pose = trajectory.interpolate_pose(time_us)
        position = np.asarray(pose.vec3, dtype=np.float64)
        return float(position[0]), float(position[1]), float(pose.yaw())

    return egomotion_history(pose_xy_yaw_at, t0_us, rule)


def route_in_local(route: Any, trajectory: Trajectory) -> np.ndarray:
    """``[N, 3]`` route waypoints in the local frame; AlpaSim's NaN padding dropped.

    AlpaSim sends them in the rig frame at ``route.timestamp_us``.
    """
    raw = np.array([[p.x, p.y, p.z] for p in route.waypoints], dtype=np.float64).reshape(-1, 3)
    waypoints: np.ndarray = raw[np.isfinite(raw).all(axis=1)]
    time_range_us = trajectory.time_range_us
    timestamp_us = min(max(int(route.timestamp_us), time_range_us.start), time_range_us.stop - 1)
    local_from_rig = np.asarray(trajectory.interpolate_pose(timestamp_us).as_se3(), dtype=np.float64)
    return waypoints @ local_from_rig[:3, :3].T + local_from_rig[:3, 3]


TRAVELLED_PATH_M = 60.0
"""How far behind the ego the route corridor reaches: the raster's rear extent."""


def travelled_path(trajectory: Trajectory, t0_us: int) -> np.ndarray:
    """``[N, 3]`` ego positions behind ``t0``, oldest first, about 4 m apart, up to 60 m back.

    nuPlan training draws every roadblock of the route, including those behind
    the ego, while AlpaSim's route starts at the ego; the ego's own past fills in
    the part behind.
    """
    start_us = trajectory.time_range_us.start
    points: list[np.ndarray] = []
    travelled, time_us = 0.0, t0_us
    previous = np.asarray(trajectory.interpolate_pose(t0_us).vec3, dtype=np.float64)
    while time_us > start_us and travelled < TRAVELLED_PATH_M:
        time_us = max(time_us - 200_000, start_us)
        point = np.asarray(trajectory.interpolate_pose(time_us).vec3, dtype=np.float64)
        travelled += float(np.linalg.norm(point[:2] - previous[:2]))
        if not points or np.linalg.norm(point[:2] - points[-1][:2]) >= 4.0:
            points.append(point)
        previous = point
    return np.array(points[::-1]).reshape(-1, 3)


class AlpasimStreamParser:
    """Builds AutoE2E inputs from AlpaSim camera frames and ego poses."""

    def __init__(
        self,
        profile: RigProfile,
        camera_slots: list[str],
        image_size: int,
        front_image_size: int,
        scene_maps: SceneMaps,
    ) -> None:
        self.assembler = ObservationAssembler(
            profile, camera_slots, image_size, front_image_size
        )
        self.profile = profile
        self.scene_maps = scene_maps
        self.cameras = self.assembler.cameras
        self.image_size = image_size
        self.front_image_size = front_image_size
        self.policy = self.assembler.policy
        self.projection = self.assembler.projection
        self.front_projection = self.assembler.front_projection

    @property
    def camera_ids(self) -> list[str]:
        return self.assembler.camera_ids

    def _frames_by_row(
        self, camera_images: dict[str, list[Any]]
    ) -> tuple[list[int], list[list[Any]]]:
        """Return row timestamps and ``[row][view]`` images, oldest row first."""
        rows: list[list[Any]] = [[] for _ in range(CONTEXT_FRAMES)]
        row_times: list[int] = []
        for view, camera in enumerate(self.cameras):
            frames = camera_images.get(camera.logical_id)
            if frames is None:
                raise ModelInputValidationError(
                    f"AutoE2E: no frames for camera {camera.logical_id}"
                )
            frames = sorted(frames, key=lambda frame: frame[0])
            if len(frames) != CONTEXT_FRAMES:
                raise ModelInputValidationError(
                    f"AutoE2E needs {CONTEXT_FRAMES} frames per camera "
                    f"(inference.context_length={CONTEXT_FRAMES}), got "
                    f"{len(frames)} for {camera.logical_id}"
                )
            for row, (timestamp_us, image) in enumerate(frames):
                if view == 0:
                    row_times.append(int(timestamp_us))
                elif abs(int(timestamp_us) - row_times[row]) > _FRAME_TIMESTAMP_TOLERANCE_US:
                    raise ModelInputValidationError(
                        f"AutoE2E: {camera.logical_id} frame {row} is "
                        f"{int(timestamp_us) - row_times[row]} us away from the "
                        f"{self.cameras[0].logical_id} frame"
                    )
                rows[row].append(image)
        spacings = np.diff(row_times)
        if np.any(
            np.abs(spacings - REACTIVE_BEVFORMER_FRAME_INTERVAL_US)
            > _FRAME_TIMESTAMP_TOLERANCE_US
        ):
            raise ModelInputValidationError(
                "AutoE2E history frames must be "
                f"{REACTIVE_BEVFORMER_FRAME_INTERVAL_US} us apart, got spacings "
                f"{spacings.tolist()}; check frame_interval_us and "
                "inference.subsample_factor"
            )
        return row_times, rows

    def parse(self, prediction_input: PredictionInput) -> ParsedObservation:
        row_times, rows = self._frames_by_row(prediction_input.camera_images)
        t0_us = row_times[CURRENT_ROW]

        if not prediction_input.ego_pose_history:
            raise ModelInputValidationError("AutoE2E: ego pose history is empty")
        trajectory = pose_trajectory(prediction_input.ego_pose_history)
        time_range_us = trajectory.time_range_us
        first_us, last_us = time_range_us.start, time_range_us.stop - 1
        earliest_needed_us = min(row_times[0], t0_us - EGOMOTION_SPAN_US)
        if first_us > earliest_needed_us or last_us < t0_us:
            raise ModelInputValidationError(
                f"AutoE2E needs ego poses from {earliest_needed_us} to {t0_us} us, "
                f"got {first_us} to {last_us} us. Let the ego follow the recording "
                "for at least 7 s (runtime.simulation_config.force_gt_duration_us)."
            )

        pose_t0 = trajectory.interpolate_pose(t0_us)
        local_to_rig_t0 = np.asarray(pose_t0.as_se3(), dtype=np.float64)
        local_to_rig_history = [
            np.asarray(trajectory.interpolate_pose(t).as_se3(), dtype=np.float64)
            for t in row_times[:CURRENT_ROW]
        ]

        egomotion = egomotion_from_poses(trajectory, t0_us, self.profile.egomotion)
        assembled = self.assembler.assemble(
            lambda view, row, size: tile_from_image(rows[row][view], size),
            local_to_rig_t0,
            local_to_rig_history,
            egomotion,
            self._navigation(prediction_input, trajectory, pose_t0, t0_us),
        )
        return ParsedObservation(
            model_inputs=assembled.model_inputs,
            initial_speed_mps=assembled.initial_speed_mps,
            t0_us=t0_us,
            pose_local_to_rig_t0=pose_t0,
        )

    def _navigation(
        self,
        prediction_input: PredictionInput,
        trajectory: Trajectory,
        pose_t0: Pose,
        t0_us: int,
    ) -> NavigationInputs:
        """The scene's map and the route AlpaSim sends, drawn as in training."""
        scene_map = (
            self.scene_maps.get(prediction_input.scene_id) if prediction_input.scene_id else None
        )
        if scene_map is None:
            return NavigationInputs()
        vec = np.asarray(pose_t0.vec3, dtype=np.float64)
        reference_pose = (float(vec[0]), float(vec[1]), float(pose_t0.yaw()))
        map_context, map_valid = scene_map.map_context(reference_pose)
        # The destination channel does not depend on the route, as in training.
        ahead = (
            route_in_local(prediction_input.route, trajectory)
            if prediction_input.route is not None
            else np.empty((0, 3))
        )
        behind = travelled_path(trajectory, t0_us) if len(ahead) else np.empty((0, 3))
        route_mask, route_valid = scene_map.route_mask(
            np.vstack([behind, ahead]), reference_pose
        )
        return NavigationInputs(
            map_context=map_context,
            route_mask=route_mask,
            map_valid=map_valid,
            route_valid=route_valid,
        )
