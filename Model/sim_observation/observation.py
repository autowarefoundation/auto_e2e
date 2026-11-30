"""The AutoE2E model inputs a simulator has to build, in one place.

The reactive BEVFormer T8 model is trained on packed data
(``data_parsing/pre_extracted.py`` and ``data_parsing/kit_scenes``). A closed
loop has to rebuild exactly those tensors from whatever its simulator streams:

* ``camera_tiles``: the current frame of every camera, squashed to a square
  tile and ImageNet-normalised;
* ``camera_history_tiles`` / ``camera_history_projection_matrix``: the seven
  frames 500 ms, 1 s, ... 3.5 s before it, with projections that map
  current-ego points into each historical image (``reference_frame:
  current_ego``);
* ``egomotion_history``: 64 rows of ``[speed, acceleration, yaw_rate,
  curvature]`` on a 10 Hz grid before ``t0``, by finite differences of the ego
  poses, with the dataset's curvature rule;
* ``map_context`` / ``route_mask``: the HD map and the route the simulator
  gives, drawn by the nuPlan training rasterizer
  (:mod:`sim_observation.navigation`). A simulator that has no map leaves them
  zero behind closed validity gates, and the model runs on its camera-only
  track.

Everything is anchored at ``t0``, the timestamp of the newest camera frame.

The driver plugins differ only in where the frames and poses come from, so
only that is left to them: :class:`ObservationAssembler` asks for a camera
tile by (view, history row) and for the poses at those rows, and
:func:`egomotion_history` asks for the ego pose at a time. Everything the
model sees is assembled here, by both simulators alike:

* ``Model/plugins/alpasim_driver`` (AlpaSim hands over a fixed-length window
  of frames and poses per prediction);
* ``Model/plugins/carla_driver`` (ACS streams frames and ego poses, and the
  plugin picks the rows out of that stream).
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from navigation.geometry import (
    AUTOE2E_NAVIGATION_GEOMETRY,
    MAP_CHANNEL_COUNT,
    ROUTE_CHANNEL_COUNT,
)
from PIL import Image
from reactive_training_contracts import (
    REACTIVE_BEVFORMER_FRAME_INTERVAL_US,
    REACTIVE_BEVFORMER_HISTORY_FRAMES,
)
from torchvision import transforms
from training.dataset_policy import (
    AUTO_E2E_TIMESTEPS,
    EGOMOTION_SIGNALS,
    adapt_egomotion_history,
    training_policy_for_dataset,
)

from .rig import CameraCalibration, EgomotionRule, RigProfile

IMAGE_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGE_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

CONTEXT_FRAMES = REACTIVE_BEVFORMER_HISTORY_FRAMES + 1
"""Camera frames per view the model consumes: seven history frames plus t0."""

CURRENT_ROW = CONTEXT_FRAMES - 1
"""Index of the ``t0`` row in a history that runs oldest first."""

HISTORY_SPAN_US = REACTIVE_BEVFORMER_HISTORY_FRAMES * REACTIVE_BEVFORMER_FRAME_INTERVAL_US
"""Camera history needed before t0 (3.5 s)."""

EGOMOTION_DT_S = 0.1
"""Row spacing of the egomotion history (the 10 Hz KITScenes timeline)."""

EGOMOTION_SPAN_US = int((AUTO_E2E_TIMESTEPS + 1) * EGOMOTION_DT_S * 1_000_000)
"""Pose history needed before t0: 64 rows plus one more for centred differences."""

FRAME_TIMESTAMP_TOLERANCE_US = 50_000
"""How far a frame may be from its 500 ms grid point.

The same tolerance as the KITScenes T8 history check in ``data_parsing/kit_scenes``.
"""

_TO_TENSOR = transforms.ToTensor()
_NORMALIZE = transforms.Normalize(IMAGE_MEAN, IMAGE_STD)


# -- camera tiles -----------------------------------------------------------


def as_rgb(source: Any) -> Image.Image:
    """An RGB image from encoded bytes, an array, a tensor or an image."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(source))) as image:
            return image.convert("RGB")
    if isinstance(source, torch.Tensor):
        source = Image.fromarray(source.cpu().numpy())
    elif isinstance(source, np.ndarray):
        source = Image.fromarray(source)
    return source.convert("RGB")


def to_tensor(image: Image.Image) -> torch.Tensor:
    """``(3, H, W)`` in ``[0, 1]``, before normalisation."""
    return _TO_TENSOR(image)


def normalize(tile: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalise a tile, as the training transform does."""
    return _NORMALIZE(tile)


def tile_from_image(source: Any, size: int) -> torch.Tensor:
    """Squash a frame to ``size x size`` and normalise it, as in training."""
    image = as_rgb(source)
    if image.size != (size, size):
        image = image.resize((size, size), resample=Image.Resampling.BILINEAR)
    return normalize(to_tensor(image))


# -- geometry ---------------------------------------------------------------


def camera_projections(
    cameras: tuple[CameraCalibration, ...], target_hw: tuple[int, int]
) -> np.ndarray:
    """``(V, 3, 4)`` projections of reference-frame points into each tile."""
    return np.stack([camera.projection(target_hw) for camera in cameras])


def history_projections(
    cameras: tuple[CameraCalibration, ...],
    local_to_rig_t0: np.ndarray,
    local_to_rig_history: list[np.ndarray],
    target_hw: tuple[int, int],
) -> np.ndarray:
    """``(H, V, 3, 4)`` projections of current-ego points into history frames.

    Mirrors ``compute_temporal_camera_projection_matrices`` in
    ``data_parsing/kit_scenes/camera.py``.
    """
    frames = []
    for local_to_rig_past in local_to_rig_history:
        past_from_current = np.linalg.inv(local_to_rig_past) @ local_to_rig_t0
        frames.append(
            np.stack(
                [
                    camera.scaled_intrinsic(target_hw)
                    @ (camera.reference_to_camera() @ past_from_current)[:3, :]
                    for camera in cameras
                ]
            )
        )
    return np.stack(frames).astype(np.float32)


# -- egomotion --------------------------------------------------------------


def egomotion_sample_times_us(t0_us: int) -> np.ndarray:
    """The 66 pose times the egomotion history is differentiated from."""
    steps = np.arange(-(AUTO_E2E_TIMESTEPS + 1), 1)
    return t0_us + (steps * EGOMOTION_DT_S * 1_000_000).astype(np.int64)


def egomotion_history(
    pose_xy_yaw_at: Callable[[int], tuple[float, float, float]],
    t0_us: int,
    rule: EgomotionRule = EgomotionRule(),
) -> np.ndarray:
    """Return the ``(64, 4)`` egomotion history ending one step before ``t0``.

    ``pose_xy_yaw_at`` gives the ego's ground-plane position and yaw at a time
    in microseconds; the caller interpolates its own trajectory.

    Mirrors ``poses_to_arrays`` / ``load_egomotion`` in
    ``data_parsing/kit_scenes/egomotion.py``: speed is the ground-plane speed,
    acceleration its time derivative, yaw rate the derivative of the unwrapped
    yaw and curvature from the dataset's ``rule`` (``yaw_rate / max(speed,
    0.1)`` for KITScenes), all by ``np.gradient`` on a 10 Hz grid. The rows are
    the 64 samples before ``t0``, as in training.
    """
    times_us = egomotion_sample_times_us(t0_us)
    positions = np.empty((len(times_us), 2), dtype=np.float64)
    yaws = np.empty(len(times_us), dtype=np.float64)
    for index, time_us in enumerate(times_us):
        x, y, yaw = pose_xy_yaw_at(int(time_us))
        positions[index] = (x, y)
        yaws[index] = yaw

    velocity = np.gradient(positions, EGOMOTION_DT_S, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    acceleration = np.gradient(speed, EGOMOTION_DT_S)
    yaw_rate = np.gradient(np.unwrap(yaws), EGOMOTION_DT_S)
    curvature = rule.curvature(yaw_rate, speed)
    egomotion = np.stack([speed, acceleration, yaw_rate, curvature], axis=1)
    # Drop the extra leading row and t0 itself: training rows are [t0-64, t0).
    return egomotion[1:-1].astype(np.float32)


# -- assembly ---------------------------------------------------------------


@dataclass(frozen=True)
class NavigationInputs:
    """The map and route rasters of one prediction, and their validity gates.

    ``map_context`` is ``[14, H, W]`` and ``route_mask`` ``[2, H, W]`` on
    :data:`~navigation.geometry.AUTOE2E_NAVIGATION_GEOMETRY`, as
    :func:`sim_observation.navigation.map_context` and
    :meth:`~sim_observation.navigation.RouteCorridor.route_mask` build them.

    The default is the camera-only track the model is evaluated on where no map
    reaches the driver: all zeros, with both gates closed.
    """

    map_context: np.ndarray | None = None
    route_mask: np.ndarray | None = None
    map_valid: bool = False
    route_valid: bool = False


def _raster(values: np.ndarray | None, channels: int) -> torch.Tensor:
    """``[1, channels, H, W]`` from a raster, or zeros where there is none."""
    height = AUTOE2E_NAVIGATION_GEOMETRY.height_px
    width = AUTOE2E_NAVIGATION_GEOMETRY.width_px
    if values is None:
        return torch.zeros(1, channels, height, width)
    if values.shape != (channels, height, width):
        raise ValueError(
            f"expected a {(channels, height, width)} raster, got {values.shape}"
        )
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).unsqueeze(0)


@dataclass
class AssembledInputs:
    """What the model is called with, and the speed the rollout starts from."""

    model_inputs: dict[str, Any]
    initial_speed_mps: float


TileSource = Callable[[int, int, int], torch.Tensor]
"""``(view, row, size) -> (3, size, size)`` normalised tile.

``view`` indexes the cameras in slot order, ``row`` the history oldest first
(``CURRENT_ROW`` is ``t0``), and ``size`` is the tile the model wants, which
is the front camera's own size for the native front tile.
"""


class ObservationAssembler:
    """Builds the model inputs of one prediction from a rig and its frames.

    The simulator plugins supply the tiles and the poses; the tensors and the
    contract (slot order, projections, zeroed map and route, the egomotion
    adaptation of the dataset policy) are this class's.
    """

    def __init__(
        self,
        profile: RigProfile,
        camera_slots: list[str],
        image_size: int,
        front_image_size: int,
    ) -> None:
        self.profile = profile
        self.cameras = profile.ordered_by_slots(camera_slots)
        self.image_size = image_size
        self.front_image_size = front_image_size
        self.policy = training_policy_for_dataset(profile.dataset_name)
        self.projection = torch.from_numpy(
            camera_projections(self.cameras, self.tile_hw)
        ).float()
        self.front_projection = torch.from_numpy(
            self.cameras[0].projection((front_image_size, front_image_size))[None]
        ).float()

    @property
    def tile_hw(self) -> tuple[int, int]:
        return (self.image_size, self.image_size)

    @property
    def camera_ids(self) -> list[str]:
        return [camera.logical_id for camera in self.cameras]

    def assemble(
        self,
        tile: TileSource,
        local_to_rig_t0: np.ndarray,
        local_to_rig_history: list[np.ndarray],
        egomotion: np.ndarray,
        navigation: NavigationInputs = NavigationInputs(),
    ) -> AssembledInputs:
        """The model inputs at ``t0``.

        ``local_to_rig_history`` holds the ego poses of the seven history rows,
        oldest first, and ``local_to_rig_t0`` the pose at ``t0``; ``egomotion``
        is the ``(64, 4)`` history of :func:`egomotion_history`; ``navigation``
        the map and route rasters, zero behind closed gates by default.
        """
        views = range(len(self.cameras))
        visual_tiles = torch.stack(
            [tile(view, CURRENT_ROW, self.image_size) for view in views]
        )
        front_camera_tile = None
        if self.profile.native_front_camera_tile:
            front_camera_tile = tile(0, CURRENT_ROW, self.front_image_size)
            visual_tiles[0] = F.interpolate(
                front_camera_tile.unsqueeze(0),
                size=self.tile_hw,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
        camera_history_tiles = torch.stack(
            [
                torch.stack([tile(view, row, self.image_size) for view in views])
                for row in range(REACTIVE_BEVFORMER_HISTORY_FRAMES)
            ]
        )
        camera_history_projection = torch.from_numpy(
            history_projections(
                self.cameras, local_to_rig_t0, local_to_rig_history, self.tile_hw
            )
        )

        egomotion_tensor = torch.from_numpy(egomotion)
        adapted_egomotion = adapt_egomotion_history(
            egomotion_tensor.reshape(1, AUTO_E2E_TIMESTEPS * EGOMOTION_SIGNALS),
            self.policy,
        )

        model_inputs: dict[str, Any] = {
            "camera_tiles": visual_tiles.unsqueeze(0),
            "camera_projection_matrix": self.projection.unsqueeze(0),
            "camera_history_tiles": camera_history_tiles.unsqueeze(0),
            "camera_history_projection_matrix": camera_history_projection.unsqueeze(0),
            "egomotion_history": adapted_egomotion,
            "visual_history": torch.zeros(1, 896),
            "map_context": _raster(navigation.map_context, MAP_CHANNEL_COUNT),
            "route_mask": _raster(navigation.route_mask, ROUTE_CHANNEL_COUNT),
            "map_valid": torch.tensor([navigation.map_valid]),
            "route_valid": torch.tensor([navigation.route_valid]),
        }
        if front_camera_tile is not None:
            model_inputs["front_camera_tile"] = front_camera_tile.unsqueeze(0)
            model_inputs["front_camera_projection_matrix"] = self.front_projection.unsqueeze(0)

        return AssembledInputs(
            model_inputs=model_inputs,
            initial_speed_mps=float(egomotion[-1, 0]),
        )
