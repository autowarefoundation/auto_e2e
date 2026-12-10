"""The camera rig AutoE2E is given, independent of the simulator.

A profile describes the cameras of one dataset rig: native intrinsics, image
size and camera-to-reference extrinsics, plus the semantic slot each camera
fills in the model input. Both driver plugins build one: the AlpaSim plugin
loads it from the calibration file of the dataset AlpaSim renders, the CARLA
plugin builds it from the cameras an ACS scenario declares.

The types live here, with :mod:`sim_observation.observation`, so that the
tensors the two simulators hand the model are built from one definition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    """One camera of a rig at its native resolution."""

    logical_id: str
    slot: str
    image_size_wh: tuple[int, int]
    intrinsic: np.ndarray
    """``(3, 3)`` pinhole intrinsics at ``image_size_wh``."""
    camera_to_reference: np.ndarray
    """``(4, 4)`` transform from camera to the rig reference frame."""

    def projection(self, target_hw: tuple[int, int]) -> np.ndarray:
        """``(3, 4)`` matrix mapping reference-frame points to target pixels.

        Matches ``compute_camera_projection_matrices`` in
        ``data_parsing/kit_scenes/camera.py``: the intrinsics are scaled per axis
        to the resized (squashed) image.
        """
        return self.scaled_intrinsic(target_hw) @ self.reference_to_camera()[:3, :]

    def scaled_intrinsic(self, target_hw: tuple[int, int]) -> np.ndarray:
        target_h, target_w = target_hw
        source_w, source_h = self.image_size_wh
        intrinsic = self.intrinsic.astype(np.float64).copy()
        intrinsic[0, :] *= target_w / source_w
        intrinsic[1, :] *= target_h / source_h
        return intrinsic

    def reference_to_camera(self) -> np.ndarray:
        return np.linalg.inv(self.camera_to_reference)


@dataclass(frozen=True)
class EgomotionRule:
    """How a dataset turns yaw rate into curvature.

    The defaults are ``data_parsing/kit_scenes/egomotion.py``; nuPlan zeroes
    and clips it (``_state_signals`` in ``data_parsing/nuplan/packing.py``).
    """

    curvature_speed_floor_mps: float = 0.1
    curvature_zero_below_mps: float | None = None
    curvature_limit: float | None = None

    def curvature(self, yaw_rate: np.ndarray, speed: np.ndarray) -> np.ndarray:
        curvature = yaw_rate / np.maximum(speed, self.curvature_speed_floor_mps)
        if self.curvature_zero_below_mps is not None:
            curvature = np.where(speed > self.curvature_zero_below_mps, curvature, 0.0)
        if self.curvature_limit is not None:
            curvature = np.clip(curvature, -self.curvature_limit, self.curvature_limit)
        return curvature


@dataclass(frozen=True)
class RigProfile:
    """Camera rig of one dataset, as recorded in a calibration JSON file."""

    name: str
    dataset_name: str
    """Dataset name understood by ``training.dataset_policy``."""
    native_front_camera_tile: bool
    """Whether the model also receives the full-resolution front camera."""
    cameras: tuple[CameraCalibration, ...]
    egomotion: EgomotionRule = EgomotionRule()

    @property
    def logical_ids(self) -> list[str]:
        return [camera.logical_id for camera in self.cameras]

    def ordered_by_slots(self, slots: list[str]) -> tuple[CameraCalibration, ...]:
        """Return the cameras in the model's slot order."""
        by_slot = {camera.slot: camera for camera in self.cameras}
        missing = [slot for slot in slots if slot not in by_slot]
        if missing:
            raise ValueError(
                f"Rig profile {self.name!r} has no camera for slots {missing}"
            )
        return tuple(by_slot[slot] for slot in slots)
