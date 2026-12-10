"""The AutoE2E input contract the closed-loop driver plugins share.

``Model/plugins/alpasim_driver`` and ``Model/plugins/carla_driver`` drive the
ego of different simulators with the same model, so they must hand it the same
tensors: two parsers that drift apart feed the model something training never
produced. Both therefore build their observation with
:mod:`sim_observation`, and this is what that module promises them. The
plugins' own tests (``test_alpasim_stream.py``) need the simulator SDKs; these
need nothing but the model code.
"""

from __future__ import annotations

import numpy as np
import pytest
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
from sim_observation import (
    CONTEXT_FRAMES,
    CURRENT_ROW,
    EGOMOTION_DT_S,
    EGOMOTION_SPAN_US,
    HISTORY_SPAN_US,
    IMAGE_MEAN,
    IMAGE_STD,
    CameraCalibration,
    EgomotionRule,
    ObservationAssembler,
    RigProfile,
    egomotion_history,
    egomotion_sample_times_us,
    history_projections,
    tile_from_image,
)
from training.dataset_policy import (
    ACCELERATION_INDEX,
    AUTO_E2E_TIMESTEPS,
    EGOMOTION_SIGNALS,
    KITSCENES_DATASET_NAME,
    NUPLAN_DATASET_NAME,
)

T0_US = 1_700_000_000_000_000
SLOTS = ["front", "front_left", "rear"]
IMAGE_SIZE = 32
FRONT_IMAGE_SIZE = 64


def _camera(logical_id: str, slot: str, yaw_deg: float) -> CameraCalibration:
    """A pinhole looking along ``yaw_deg``, mounted 2 m ahead of the rear axle."""
    yaw = np.deg2rad(yaw_deg)
    rotation = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    # The optical frame (x right, y down, z forward) inside the rig frame.
    optical = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    camera_to_reference = np.eye(4)
    camera_to_reference[:3, :3] = rotation @ optical
    camera_to_reference[:3, 3] = (2.0, 0.0, 1.5)
    return CameraCalibration(
        logical_id=logical_id,
        slot=slot,
        image_size_wh=(1920, 1080),
        intrinsic=np.array([[960.0, 0.0, 960.0], [0.0, 960.0, 540.0], [0.0, 0.0, 1.0]]),
        camera_to_reference=camera_to_reference,
    )


def _profile(dataset_name: str = NUPLAN_DATASET_NAME, native_front: bool = True) -> RigProfile:
    return RigProfile(
        name="test_rig",
        dataset_name=dataset_name,
        native_front_camera_tile=native_front,
        cameras=(
            _camera("CAM_F0", "front", 0.0),
            _camera("CAM_L0", "front_left", 55.0),
            _camera("CAM_B0", "rear", 180.0),
        ),
        egomotion=EgomotionRule(),
    )


def _arc(speed_mps: float, yaw_rate_rps: float):
    """``pose_xy_yaw_at`` for a constant-curvature arc through ``t0``."""

    def pose_xy_yaw_at(time_us: int) -> tuple[float, float, float]:
        t = (time_us - T0_US) / 1e6
        yaw = yaw_rate_rps * t
        if yaw_rate_rps == 0.0:
            return speed_mps * t, 0.0, 0.0
        radius = speed_mps / yaw_rate_rps
        return radius * np.sin(yaw), radius * (1.0 - np.cos(yaw)), yaw

    return pose_xy_yaw_at


def _se3(x: float, y: float, yaw: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    matrix[:2, 3] = (x, y)
    return matrix


# -- the timing contract ----------------------------------------------------


def test_history_spans_match_the_training_contract() -> None:
    assert CONTEXT_FRAMES == REACTIVE_BEVFORMER_HISTORY_FRAMES + 1
    assert CURRENT_ROW == CONTEXT_FRAMES - 1
    assert HISTORY_SPAN_US == REACTIVE_BEVFORMER_HISTORY_FRAMES * REACTIVE_BEVFORMER_FRAME_INTERVAL_US
    # 64 egomotion rows at 10 Hz, plus one more for the centred differences.
    assert EGOMOTION_SPAN_US == int((AUTO_E2E_TIMESTEPS + 1) * EGOMOTION_DT_S * 1e6)


def test_egomotion_is_sampled_on_the_10_hz_grid_ending_at_t0() -> None:
    times = egomotion_sample_times_us(T0_US)
    assert len(times) == AUTO_E2E_TIMESTEPS + 2
    assert times[-1] == T0_US
    assert np.all(np.diff(times) == int(EGOMOTION_DT_S * 1e6))


# -- egomotion --------------------------------------------------------------


def test_egomotion_of_a_straight_drive() -> None:
    history = egomotion_history(_arc(speed_mps=12.0, yaw_rate_rps=0.0), T0_US)
    assert history.shape == (AUTO_E2E_TIMESTEPS, EGOMOTION_SIGNALS)
    assert history.dtype == np.float32
    speed, acceleration, yaw_rate, curvature = history.T
    np.testing.assert_allclose(speed, 12.0, atol=1e-4)
    np.testing.assert_allclose(acceleration, 0.0, atol=1e-4)
    np.testing.assert_allclose(yaw_rate, 0.0, atol=1e-9)
    np.testing.assert_allclose(curvature, 0.0, atol=1e-9)


def test_egomotion_of_a_turn_is_the_dataset_curvature() -> None:
    speed_mps, yaw_rate_rps = 8.0, 0.2
    history = egomotion_history(_arc(speed_mps, yaw_rate_rps), T0_US)
    speed, _, yaw_rate, curvature = history.T
    np.testing.assert_allclose(speed, speed_mps, rtol=1e-3)
    np.testing.assert_allclose(yaw_rate, yaw_rate_rps, rtol=1e-6)
    np.testing.assert_allclose(curvature, yaw_rate_rps / speed_mps, rtol=1e-3)


def test_nuplan_zeroes_and_clips_the_curvature_of_a_crawl() -> None:
    rule = EgomotionRule(
        curvature_speed_floor_mps=0.5, curvature_zero_below_mps=0.5, curvature_limit=0.5
    )
    crawling = egomotion_history(_arc(speed_mps=0.2, yaw_rate_rps=0.3), T0_US, rule)
    np.testing.assert_array_equal(crawling[:, 3], 0.0)
    turning = egomotion_history(_arc(speed_mps=1.0, yaw_rate_rps=2.0), T0_US, rule)
    assert np.all(np.abs(turning[:, 3]) <= 0.5)


# -- projections ------------------------------------------------------------


def test_history_projection_of_a_still_ego_is_the_camera_projection() -> None:
    cameras = _profile().cameras
    pose = _se3(10.0, -3.0, 0.4)
    history = history_projections(cameras, pose, [pose] * REACTIVE_BEVFORMER_HISTORY_FRAMES, (512, 512))
    assert history.shape == (REACTIVE_BEVFORMER_HISTORY_FRAMES, len(cameras), 3, 4)
    assert history.dtype == np.float32
    expected = np.stack([camera.projection((512, 512)) for camera in cameras])
    np.testing.assert_allclose(history[0], expected, atol=1e-6)


def test_history_projection_maps_current_ego_points_into_the_past_image() -> None:
    camera = _profile().cameras[0]
    now, past = _se3(10.0, 0.0, 0.0), _se3(2.0, 0.0, 0.0)
    history = history_projections((camera,), now, [past], (512, 512))
    # A point 5 m ahead of the current ego is 13 m ahead of the past one.
    pixel = history[0, 0] @ np.array([5.0, 0.0, 0.0, 1.0])
    expected = camera.projection((512, 512)) @ np.array([13.0, 0.0, 0.0, 1.0])
    assert pixel[2] > 0 and expected[2] > 0, "the point must be in front of the camera"
    np.testing.assert_allclose(pixel / pixel[2], expected / expected[2], rtol=1e-5)


# -- tiles ------------------------------------------------------------------

def test_tile_is_squashed_to_a_square_and_imagenet_normalised() -> None:
    image = Image.new("RGB", (1920, 1080), (255, 0, 0))
    tile = tile_from_image(image, 64)
    assert tile.shape == (3, 64, 64)
    channel_means = tile.mean(dim=(1, 2))
    expected = [(value - mean) / std for value, mean, std in zip((1.0, 0.0, 0.0), IMAGE_MEAN, IMAGE_STD)]
    np.testing.assert_allclose(channel_means.numpy(), expected, atol=1e-5)


def test_tile_accepts_encoded_frames_and_arrays_alike() -> None:
    import io

    array = np.random.default_rng(0).integers(0, 256, (57, 88, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    assert torch.equal(tile_from_image(array, 32), tile_from_image(buffer.getvalue(), 32))


# -- assembly ---------------------------------------------------------------


class _Tiles:
    """A tile source that records what the assembler asked for."""

    def __init__(self) -> None:
        self.requests: list[tuple[int, int, int]] = []

    def __call__(self, view: int, row: int, size: int) -> torch.Tensor:
        self.requests.append((view, row, size))
        generator = torch.Generator().manual_seed(100 * view + row)
        return torch.rand(3, size, size, generator=generator)


def _assemble(profile: RigProfile | None = None, tiles: _Tiles | None = None):
    profile = profile or _profile()
    tiles = tiles or _Tiles()
    assembler = ObservationAssembler(profile, SLOTS, IMAGE_SIZE, FRONT_IMAGE_SIZE)
    egomotion = egomotion_history(_arc(9.0, 0.1), T0_US, profile.egomotion)
    poses = [_se3(-i * 0.9, 0.0, 0.0) for i in reversed(range(REACTIVE_BEVFORMER_HISTORY_FRAMES))]
    return assembler, tiles, egomotion, assembler.assemble(tiles, _se3(0.0, 0.0, 0.0), poses, egomotion)


def test_assembled_inputs_are_the_release_contract() -> None:
    _, _, _, assembled = _assemble()
    inputs = assembled.model_inputs
    views = len(SLOTS)
    height, width = AUTOE2E_NAVIGATION_GEOMETRY.height_px, AUTOE2E_NAVIGATION_GEOMETRY.width_px
    assert inputs["camera_tiles"].shape == (1, views, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert inputs["camera_projection_matrix"].shape == (1, views, 3, 4)
    assert inputs["camera_history_tiles"].shape == (
        1, REACTIVE_BEVFORMER_HISTORY_FRAMES, views, 3, IMAGE_SIZE, IMAGE_SIZE
    )
    assert inputs["camera_history_projection_matrix"].shape == (
        1, REACTIVE_BEVFORMER_HISTORY_FRAMES, views, 3, 4
    )
    assert inputs["egomotion_history"].shape == (1, AUTO_E2E_TIMESTEPS * EGOMOTION_SIGNALS)
    assert inputs["visual_history"].shape == (1, 896)
    assert inputs["map_context"].shape == (1, MAP_CHANNEL_COUNT, height, width)
    assert inputs["route_mask"].shape == (1, ROUTE_CHANNEL_COUNT, height, width)
    assert inputs["front_camera_tile"].shape == (1, 3, FRONT_IMAGE_SIZE, FRONT_IMAGE_SIZE)
    assert inputs["front_camera_projection_matrix"].shape == (1, 1, 3, 4)


def test_map_and_route_stay_closed_so_the_model_runs_camera_only() -> None:
    _, _, _, assembled = _assemble()
    inputs = assembled.model_inputs
    assert not bool(inputs["map_valid"].any())
    assert not bool(inputs["route_valid"].any())
    assert inputs["map_valid"].dtype == torch.bool and inputs["route_valid"].dtype == torch.bool
    assert not bool(inputs["map_context"].any())
    assert not bool(inputs["route_mask"].any())


def test_every_view_and_history_row_is_asked_for_once() -> None:
    _, tiles, _, _ = _assemble()
    tile_requests = [r for r in tiles.requests if r[2] == IMAGE_SIZE]
    assert sorted(tile_requests) == sorted(
        (view, row, IMAGE_SIZE) for view in range(len(SLOTS)) for row in range(CONTEXT_FRAMES)
    )
    # The front camera is asked for a second time, at its own resolution.
    assert [r for r in tiles.requests if r[2] == FRONT_IMAGE_SIZE] == [(0, CURRENT_ROW, FRONT_IMAGE_SIZE)]


def test_front_view_tile_is_the_downsampled_native_tile() -> None:
    _, _, _, assembled = _assemble()
    inputs = assembled.model_inputs
    expected = F.interpolate(
        inputs["front_camera_tile"], size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear", align_corners=False, antialias=True,
    )
    assert torch.equal(inputs["camera_tiles"][:, 0], expected[0].unsqueeze(0))


def test_a_rig_without_a_native_front_tile_omits_it() -> None:
    tiles = _Tiles()
    _, _, _, assembled = _assemble(_profile(native_front=False), tiles)
    assert "front_camera_tile" not in assembled.model_inputs
    assert "front_camera_projection_matrix" not in assembled.model_inputs
    assert all(request[2] == IMAGE_SIZE for request in tiles.requests)


def test_camera_projections_follow_the_slot_order() -> None:
    profile = _profile()
    reordered = ObservationAssembler(profile, ["rear", "front", "front_left"], IMAGE_SIZE, FRONT_IMAGE_SIZE)
    assert reordered.camera_ids == ["CAM_B0", "CAM_F0", "CAM_L0"]
    tile_hw = (IMAGE_SIZE, IMAGE_SIZE)
    np.testing.assert_allclose(
        reordered.projection[0].numpy(), profile.cameras[2].projection(tile_hw), rtol=1e-6
    )


def test_a_slot_the_rig_cannot_fill_is_refused() -> None:
    with pytest.raises(ValueError, match="no camera for slots"):
        ObservationAssembler(_profile(), ["front", "rear_right"], IMAGE_SIZE, FRONT_IMAGE_SIZE)


def test_initial_speed_is_the_last_egomotion_row() -> None:
    _, _, egomotion, assembled = _assemble()
    assert assembled.initial_speed_mps == pytest.approx(float(egomotion[-1, 0]))


def test_the_dataset_policy_adapts_the_egomotion_history() -> None:
    """KITScenes masks the last acceleration; nuPlan passes it through."""
    _, _, nuplan_egomotion, nuplan = _assemble(_profile(NUPLAN_DATASET_NAME))
    _, _, kitscenes_egomotion, kitscenes = _assemble(_profile(KITSCENES_DATASET_NAME))
    rows = (1, AUTO_E2E_TIMESTEPS, EGOMOTION_SIGNALS)
    nuplan_rows = nuplan.model_inputs["egomotion_history"].reshape(rows)
    kitscenes_rows = kitscenes.model_inputs["egomotion_history"].reshape(rows)
    assert nuplan_rows[0, -1, ACCELERATION_INDEX] == pytest.approx(
        float(nuplan_egomotion[-1, ACCELERATION_INDEX])
    )
    assert kitscenes_rows[0, -1, ACCELERATION_INDEX] == 0.0
    np.testing.assert_allclose(nuplan_egomotion, kitscenes_egomotion)


# -- the plugins actually use it --------------------------------------------


@pytest.mark.parametrize(
    "module",
    [
        "plugins/alpasim_driver/alpasim_autoe2e/parser.py",
        "plugins/carla_driver/acs_autoe2e/observation.py",
    ],
)
def test_both_driver_plugins_build_their_inputs_here(module: str) -> None:
    """Guards against a second copy of the contract growing back."""
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / module).read_text(encoding="utf-8")
    assert "from sim_observation.observation import" in source
    assert "ObservationAssembler" in source
