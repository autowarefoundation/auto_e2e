"""Camera rig profiles shipped with the AutoE2E AlpaSim driver plugin.

A profile describes the cameras of one dataset rig: native intrinsics, image
size and camera-to-reference extrinsics, plus the semantic slot each camera
fills in the model input. The plugin selects the profile whose cameras match
the cameras AlpaSim renders, so the model receives the projections it was
trained with.

The profile types themselves are :mod:`sim_observation.rig`, shared with the
CARLA plugin; this module finds and loads the JSON files that describe the
dataset rigs, and re-exports the types for the plugin and its tools.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from sim_observation.observation import IMAGE_MEAN, IMAGE_STD
from sim_observation.rig import CameraCalibration, EgomotionRule, RigProfile

__all__ = [
    "CALIBRATION_DIR",
    "IMAGE_MEAN",
    "IMAGE_STD",
    "CameraCalibration",
    "EgomotionRule",
    "RigProfile",
    "available_rig_profiles",
    "find_rig_profile",
    "load_rig_profile",
]

CALIBRATION_DIR = Path(__file__).resolve().parent / "configs" / "calibration"


def load_rig_profile(path: str | Path) -> RigProfile:
    """Load a calibration profile written by ``tools/export_*_calibration.py``."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    cameras = tuple(
        CameraCalibration(
            logical_id=entry["logical_id"],
            slot=entry["slot"],
            image_size_wh=(int(entry["image_size_wh"][0]), int(entry["image_size_wh"][1])),
            intrinsic=np.asarray(entry["intrinsic"], dtype=np.float64),
            camera_to_reference=np.asarray(entry["camera_to_reference"], dtype=np.float64),
        )
        for entry in payload["cameras"]
    )
    for camera in cameras:
        if camera.intrinsic.shape != (3, 3) or camera.camera_to_reference.shape != (4, 4):
            raise ValueError(f"{path}: camera {camera.logical_id} has malformed matrices")
    return RigProfile(
        name=path.stem,
        dataset_name=payload["dataset_name"],
        native_front_camera_tile=bool(payload.get("native_front_camera_tile", False)),
        cameras=cameras,
        egomotion=EgomotionRule(**payload.get("egomotion", {})),
    )


def available_rig_profiles() -> list[RigProfile]:
    return [load_rig_profile(path) for path in sorted(CALIBRATION_DIR.glob("*.json"))]


def find_rig_profile(camera_ids: list[str]) -> RigProfile:
    """Return the profile whose cameras are exactly ``camera_ids``.

    ``AUTOE2E_RIG_PROFILE`` may name a profile file to use instead of the
    shipped ones, e.g. for a world recorded with another calibration revision.
    """
    requested = set(camera_ids)
    override = os.environ.get("AUTOE2E_RIG_PROFILE")
    profiles = [load_rig_profile(override)] if override else available_rig_profiles()
    for profile in profiles:
        if set(profile.logical_ids) == requested:
            return profile
    known = {profile.name: profile.logical_ids for profile in profiles}
    raise ValueError(
        f"No calibration profile matches the cameras {sorted(requested)}. "
        f"Known profiles: {known}"
    )
