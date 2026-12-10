"""The camera rig AutoE2E sees in a CARLA scenario.

ACS declares every camera it renders at session start, and the model's projections
are built from those declarations rather than from the dataset's calibration file:
if the rendered rig is not quite the dataset's, the projections still describe the
images CARLA actually produced. The dataset profile contributes only what a
declaration cannot say -- each camera's model slot, the dataset policy and the
curvature rule.

Where a camera is declared through an F-theta lens, or not declared at all, it is
drawn as a virtual pinhole at the dataset's mount from the fisheye cameras that see
it (`test_acs_lens.py` covers the drawing itself).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "carla_driver"
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

pytest.importorskip("carla_driver_interface")

from acs_autoe2e.rig import (  # noqa: E402
    dataset_profile,
    pinhole_from_declaration,
    profile_from_session,
)
from carla_driver_interface.geometry import Pose  # noqa: E402
from carla_driver_interface.protocol import AvailableCamera, CameraSpec  # noqa: E402
from sim_observation.rig import CameraCalibration, EgomotionRule, RigProfile  # noqa: E402

SIZE = (320, 240)
FOCAL = 160.0
TILE = (64, 64)


def _intrinsic(focal: float = FOCAL) -> np.ndarray:
    return np.array(
        [[focal, 0.0, SIZE[0] / 2 - 0.5], [0.0, focal, SIZE[1] / 2 - 0.5], [0.0, 0.0, 1.0]]
    )


def _mount(x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    """A camera's optical frame in the rig frame, turned ``yaw`` about its down axis."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", yaw).as_matrix()
    pose[:3, 3] = (x, y, 0.0)
    return pose


def _declared(
    logical_id: str,
    mount: np.ndarray,
    *,
    ftheta: bool = False,
    focal: float = FOCAL,
    radial: tuple[float, ...] = (),
    max_angle: float = 1.4,
) -> AvailableCamera:
    """One camera as ACS declares it, in contract revision 2."""
    spec = CameraSpec(logical_id=logical_id, resolution_w=SIZE[0], resolution_h=SIZE[1])
    if ftheta:
        spec.ftheta_param.principal_point_x = SIZE[0] / 2 - 0.5
        spec.ftheta_param.principal_point_y = SIZE[1] / 2 - 0.5
        spec.ftheta_param.angle_to_pixeldist_poly.extend([0.0, focal])
        spec.ftheta_param.max_angle = max_angle
        spec.ftheta_param.linear_cde.linear_c = 1.0
    else:
        spec.opencv_pinhole_param.focal_length_x = focal
        spec.opencv_pinhole_param.focal_length_y = focal
        spec.opencv_pinhole_param.principal_point_x = SIZE[0] / 2 - 0.5
        spec.opencv_pinhole_param.principal_point_y = SIZE[1] / 2 - 0.5
        if radial:
            spec.opencv_pinhole_param.radial_coeffs.extend(radial)
    pose = Pose.from_rotation(mount[:3, 3], Rotation.from_matrix(mount[:3, :3]))
    return AvailableCamera(
        logical_id=logical_id, intrinsics=spec, rig_to_camera=pose.to_proto()
    )


def _camera(logical_id: str, slot: str, mount: np.ndarray) -> CameraCalibration:
    return CameraCalibration(
        logical_id=logical_id,
        slot=slot,
        image_size_wh=SIZE,
        intrinsic=_intrinsic(),
        camera_to_reference=mount,
    )


def _dataset() -> RigProfile:
    return RigProfile(
        name="test_rig",
        dataset_name="nuplan/nuplan-v1.1",
        native_front_camera_tile=True,
        cameras=(
            _camera("CAM_F0", "front", _mount()),
            _camera("CAM_L0", "front_left", _mount(yaw=-0.6)),
        ),
        egomotion=EgomotionRule(curvature_limit=0.5),
    )


# -- the shipped profiles ---------------------------------------------------


def test_a_shipped_profile_is_found_by_name() -> None:
    profile = dataset_profile("nuplan")
    assert profile.name == "nuplan"
    assert profile.dataset_name == "nuplan/nuplan-v1.1"
    assert "CAM_F0" in profile.logical_ids


def test_a_profile_file_is_found_by_path() -> None:
    path = (
        _PLUGIN_DIR.parent
        / "alpasim_driver" / "alpasim_autoe2e" / "configs" / "calibration" / "kit_scenes.json"
    )
    assert dataset_profile(str(path)).name == "kit_scenes"


# -- one declaration --------------------------------------------------------


def test_a_declared_pinhole_is_taken_as_declared() -> None:
    camera = pinhole_from_declaration(_declared("CAM_F0", _mount(x=2.0)), "front")
    assert camera.logical_id == "CAM_F0" and camera.slot == "front"
    assert camera.image_size_wh == SIZE
    np.testing.assert_allclose(camera.intrinsic, _intrinsic(), atol=1e-6)
    np.testing.assert_allclose(camera.camera_to_reference, _mount(x=2.0), atol=1e-6)


def test_a_camera_that_is_neither_pinhole_nor_declared_is_refused() -> None:
    spec = CameraSpec(logical_id="CAM_F0", resolution_w=SIZE[0], resolution_h=SIZE[1])
    bare = AvailableCamera(
        logical_id="CAM_F0", intrinsics=spec, rig_to_camera=Pose.identity().to_proto()
    )
    with pytest.raises(ValueError, match="needs a pinhole or F-theta camera"):
        pinhole_from_declaration(bare, "front")


def test_a_distorted_pinhole_is_refused_rather_than_ignored() -> None:
    """The model's projections are a pinhole's; a distorted image is not one."""
    with pytest.raises(ValueError, match="lens distortion is not supported"):
        pinhole_from_declaration(_declared("CAM_F0", _mount(), radial=(0.1, 0.0)), "front")


def test_zero_distortion_coefficients_are_no_distortion() -> None:
    camera = pinhole_from_declaration(
        _declared("CAM_F0", _mount(), radial=(0.0, 0.0, 0.0)), "front"
    )
    assert camera.logical_id == "CAM_F0"


# -- the session's rig ------------------------------------------------------


def test_a_rig_of_declared_pinholes_needs_no_virtual_view() -> None:
    dataset = _dataset()
    declared = {
        "CAM_F0": _declared("CAM_F0", _mount(x=1.5)),
        "CAM_L0": _declared("CAM_L0", _mount(yaw=-0.6)),
    }
    profile, views = profile_from_session(declared, dataset, TILE)

    assert views == {}
    assert profile.logical_ids == ["CAM_F0", "CAM_L0"]
    # Taken as declared, not from the dataset: the mount is the rendered one.
    np.testing.assert_allclose(
        profile.cameras[0].camera_to_reference, _mount(x=1.5), atol=1e-6
    )


def test_the_dataset_contributes_the_slots_and_the_policy() -> None:
    dataset = _dataset()
    declared = {name: _declared(name, _mount()) for name in dataset.logical_ids}
    profile, _ = profile_from_session(declared, dataset, TILE)

    assert profile.name == "test_rig@carla"
    assert profile.dataset_name == dataset.dataset_name
    assert profile.native_front_camera_tile == dataset.native_front_camera_tile
    assert profile.egomotion == dataset.egomotion
    assert [camera.slot for camera in profile.cameras] == ["front", "front_left"]


def test_a_camera_ACS_does_not_render_is_ignored() -> None:
    """ACS may render extra cameras for recording; the model takes the rig's."""
    dataset = _dataset()
    declared = {name: _declared(name, _mount()) for name in dataset.logical_ids}
    declared["CAM_RECORD"] = _declared("CAM_RECORD", _mount(y=3.0))
    profile, _ = profile_from_session(declared, dataset, TILE)
    assert "CAM_RECORD" not in profile.logical_ids


def test_a_camera_declared_through_f_theta_is_rectified_at_its_declared_pose() -> None:
    dataset = _dataset()
    declared = {
        "CAM_F0": _declared("CAM_F0", _mount(x=1.5), ftheta=True),
        "CAM_L0": _declared("CAM_L0", _mount(yaw=-0.6)),
    }
    profile, views = profile_from_session(declared, dataset, TILE)

    assert set(views) == {"CAM_F0"}
    assert views["CAM_F0"].source_ids == ["CAM_F0"], "rectified from itself"
    front, = [camera for camera in profile.cameras if camera.logical_id == "CAM_F0"]
    # The virtual camera is the dataset's, at the pose ACS declared.
    np.testing.assert_allclose(front.intrinsic, dataset.cameras[0].intrinsic, atol=1e-6)
    np.testing.assert_allclose(front.camera_to_reference, _mount(x=1.5), atol=1e-6)


def test_a_camera_that_is_not_declared_is_drawn_from_the_lenses_that_see_it() -> None:
    dataset = _dataset()
    declared = {
        "CAM_F0": _declared("CAM_F0", _mount()),
        # CAM_L0 is not declared; a wide lens looking its way must stand in.
        "HYPERION_L": _declared("HYPERION_L", _mount(yaw=-0.6), ftheta=True),
    }
    profile, views = profile_from_session(declared, dataset, TILE)

    assert set(views) == {"CAM_L0"}
    assert views["CAM_L0"].source_ids == ["HYPERION_L"]
    left, = [camera for camera in profile.cameras if camera.logical_id == "CAM_L0"]
    # Drawn at the dataset's mount, because nothing declared one for it.
    np.testing.assert_allclose(left.camera_to_reference, _mount(yaw=-0.6), atol=1e-6)


# Narrow enough that no one lens covers CAM_L0 on its own, so the ranking and the
# filling-in below are about two lenses that both draw, not about one that does.
_NARROW = 0.6


def _two_lens_session() -> dict:
    return {
        "CAM_F0": _declared("CAM_F0", _mount()),
        "HYPERION_EDGE": _declared(
            "HYPERION_EDGE", _mount(yaw=-1.3), ftheta=True, max_angle=_NARROW
        ),
        "HYPERION_L": _declared(
            "HYPERION_L", _mount(yaw=-0.6), ftheta=True, max_angle=_NARROW
        ),
    }


def test_the_lens_that_sees_most_of_a_view_draws_it_first() -> None:
    _, views = profile_from_session(_two_lens_session(), _dataset(), TILE)
    view = views["CAM_L0"]

    assert view.source_ids == ["HYPERION_L", "HYPERION_EDGE"], "nearest lens first"
    coverage = view.coverage_by_source(TILE)
    assert coverage == sorted(coverage, reverse=True)
    assert all(0.0 < seen < 1.0 for seen in coverage), "neither covers it alone"


def test_a_second_lens_fills_in_what_the_first_leaves() -> None:
    _, views = profile_from_session(_two_lens_session(), _dataset(), TILE)
    view = views["CAM_L0"]
    alone = view.coverage_by_source(TILE)[0]
    assert view.grids(TILE)[1] > alone, "together they draw more than the first does"


def test_a_lens_that_sees_none_of_a_view_does_not_draw_it() -> None:
    declared = _two_lens_session()
    declared["HYPERION_BEHIND"] = _declared(
        "HYPERION_BEHIND", _mount(yaw=3.0), ftheta=True, max_angle=_NARROW
    )
    _, views = profile_from_session(declared, _dataset(), TILE)
    assert "HYPERION_BEHIND" not in views["CAM_L0"].source_ids


def test_a_camera_nothing_can_stand_in_for_stops_the_session() -> None:
    """Better than driving on a black tile the model was never trained on."""
    dataset = _dataset()
    declared = {"CAM_F0": _declared("CAM_F0", _mount())}
    with pytest.raises(ValueError, match="CAM_L0"):
        profile_from_session(declared, dataset, TILE)


def test_that_refusal_says_what_the_scenario_did_declare() -> None:
    dataset = _dataset()
    declared = {"CAM_F0": _declared("CAM_F0", _mount())}
    with pytest.raises(ValueError, match="CAM_F0"):
        profile_from_session(declared, dataset, TILE)


# -- what the projections are built from ------------------------------------


def test_the_projections_are_the_rendered_rigs_not_the_datasets() -> None:
    """The point of building the rig from the declarations."""
    dataset = _dataset()
    rendered = _mount(x=1.5, yaw=0.2)
    declared = {
        "CAM_F0": _declared("CAM_F0", rendered, focal=FOCAL * 2),
        "CAM_L0": _declared("CAM_L0", _mount(yaw=-0.6)),
    }
    profile, _ = profile_from_session(declared, dataset, TILE)
    front, = [camera for camera in profile.cameras if camera.logical_id == "CAM_F0"]

    np.testing.assert_allclose(
        front.projection(TILE),
        front.scaled_intrinsic(TILE) @ np.linalg.inv(rendered)[:3, :],
        atol=1e-9,
    )
    assert front.intrinsic[0, 0] == pytest.approx(FOCAL * 2)
