"""One policy, one rig, and the simulator a run names.

AutoE2E drives the ego of both simulators through one contract -- alpasim's
``egodriver`` gRPC -- and since both plugins build their model inputs from
`sim_observation`, the simulator is a choice a run makes rather than a different
driver. `tools/driver_preset.py` writes that choice's config from one rig
description, and what has to hold is that the choice changes nothing the model sees:
the same policy, the same cameras, in the same places, spanning the same angles.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_TOOLS = Path(__file__).resolve().parents[1] / "plugins" / "carla_driver" / "tools"
_PLUGIN_DIR = _TOOLS.parent
for _path in (str(_PLUGIN_DIR), str(_TOOLS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

pytest.importorskip("carla_driver_interface")

import driver_preset  # noqa: E402
from acs_autoe2e.rig import dataset_profile  # noqa: E402

CARLA_RIG = "nuplan"
ALPASIM_RIG = "nuplan_nurec"
"""The same rig: `nuplan_nurec` is `nuplan` renamed onto the NuRec scene cameras."""


@pytest.fixture(scope="module")
def carla_preset() -> dict:
    return yaml.safe_load(
        driver_preset.preset_yaml(
            CARLA_RIG, vehicle="vehicle.lincoln.mkz", rear_axle_x=-1.425,
            wheelbase=2.85, fps=10.0, warmup_s=7.0,
        )
    )


@pytest.fixture(scope="module")
def alpasim_preset() -> dict:
    return yaml.safe_load(driver_preset.alpasim_driver_file(ALPASIM_RIG))


# -- the two profiles are one rig -------------------------------------------


def test_the_two_profiles_are_the_same_rig_under_two_names() -> None:
    carla, alpasim = dataset_profile(CARLA_RIG), dataset_profile(ALPASIM_RIG)
    assert [c.slot for c in carla.cameras] == [c.slot for c in alpasim.cameras]
    assert carla.logical_ids != alpasim.logical_ids, "the ids are the simulator's"
    for one, other in zip(carla.cameras, alpasim.cameras):
        np.testing.assert_allclose(one.camera_to_reference, other.camera_to_reference)
        np.testing.assert_allclose(one.intrinsic, other.intrinsic)
        assert one.image_size_wh == other.image_size_wh


# -- one policy -------------------------------------------------------------


def test_both_simulators_run_one_policy(carla_preset: dict, alpasim_preset: dict) -> None:
    assert alpasim_preset["policy"] == driver_preset.POLICY
    # ACS dials the policy rather than starting it, so the preset names no policy;
    # the comment that tells you how to start it does.
    assert carla_preset["driver"]["policy_timestep_s"] == 0.1


# -- one rig, whichever simulator -------------------------------------------


def _carla_cameras(preset: dict) -> dict[str, dict]:
    return {camera["logical_id"]: camera for camera in preset["driver"]["cameras"]}


def _alpasim_cameras(preset: dict) -> dict[str, dict]:
    return {
        camera["logical_id"]: camera
        for camera in preset["runtime"]["extra_cameras"]
    }


def test_both_place_every_camera_of_the_rig(carla_preset: dict, alpasim_preset: dict) -> None:
    carla, alpasim = dataset_profile(CARLA_RIG), dataset_profile(ALPASIM_RIG)
    assert set(_carla_cameras(carla_preset)) == set(carla.logical_ids)
    assert set(_alpasim_cameras(alpasim_preset)) == set(alpasim.logical_ids)


def test_both_place_every_camera_in_the_same_place(
    carla_preset: dict, alpasim_preset: dict
) -> None:
    """CARLA's frame is left-handed and hangs off the actor; alpasim's is the rig's."""
    rear_axle_x = carla_preset["driver"]["rear_axle_offset_m"]
    for one, other in zip(dataset_profile(CARLA_RIG).cameras, dataset_profile(ALPASIM_RIG).cameras):
        in_carla = _carla_cameras(carla_preset)[one.logical_id]
        in_alpasim = _alpasim_cameras(alpasim_preset)[other.logical_id]
        # Undo CARLA's mirror and its actor-origin shift.
        np.testing.assert_allclose(
            [
                in_carla["position_x"] - rear_axle_x,
                -in_carla["position_y"],
                in_carla["position_z"],
            ],
            in_alpasim["rig_to_camera"]["translation_m"],
            atol=1e-3,
        )


def test_both_turn_every_camera_the_same_way(carla_preset: dict) -> None:
    """CARLA yaws to the right; the rig frame yaws to the left."""
    rig = dataset_profile(CARLA_RIG)
    for camera in rig.cameras:
        in_carla = _carla_cameras(carla_preset)[camera.logical_id]
        roll, pitch, yaw = driver_preset.body_rpy(camera.camera_to_reference)
        assert in_carla["yaw"] == pytest.approx(-math.degrees(yaw), abs=1e-3)
        assert in_carla["pitch"] == pytest.approx(math.degrees(pitch), abs=1e-3)
        assert in_carla["roll"] == pytest.approx(math.degrees(roll), abs=1e-3)


def test_both_span_the_same_angle_across_the_image(carla_preset: dict) -> None:
    for camera in dataset_profile(CARLA_RIG).cameras:
        in_carla = _carla_cameras(carla_preset)[camera.logical_id]
        width, _ = camera.image_size_wh
        assert in_carla["fov"] == pytest.approx(
            driver_preset.horizontal_fov_deg(camera.intrinsic, width), abs=1e-3
        )


def test_alpasim_renders_the_profiles_own_intrinsics(alpasim_preset: dict) -> None:
    """Not a hfov's square pixels: nuPlan's rectified camera has fy > fx."""
    for camera in dataset_profile(ALPASIM_RIG).cameras:
        pinhole = _alpasim_cameras(alpasim_preset)[camera.logical_id]["intrinsics"]
        focal = pinhole["opencv_pinhole"]["focal_length"]
        principal = pinhole["opencv_pinhole"]["principal_point"]
        assert focal == pytest.approx([camera.intrinsic[0, 0], camera.intrinsic[1, 1]], abs=1e-3)
        assert principal == pytest.approx(
            [camera.intrinsic[0, 2], camera.intrinsic[1, 2]], abs=1e-3
        )
    front = _alpasim_cameras(alpasim_preset)["camera_front_wide_120fov"]
    fx, fy = front["intrinsics"]["opencv_pinhole"]["focal_length"]
    assert fy > fx, "the test would pass on a hfov's square pixels without this"


def test_the_alpasim_entries_are_the_plugins_own(alpasim_preset: dict) -> None:
    """One definition of an extra_cameras entry, not a second one written here."""
    sys.path.insert(0, str(_TOOLS.parents[1] / "alpasim_driver" / "tools"))
    from profile_to_extra_cameras import extra_cameras

    profile = dataset_profile(ALPASIM_RIG)
    expected = json.loads(json.dumps(extra_cameras({
        "cameras": [
            {
                "logical_id": camera.logical_id,
                "camera_to_reference": np.asarray(camera.camera_to_reference).tolist(),
                "intrinsic": np.asarray(camera.intrinsic).tolist(),
                "image_size_wh": list(camera.image_size_wh),
            }
            for camera in profile.cameras
        ]
    })))
    assert alpasim_preset["runtime"]["extra_cameras"] == expected


def test_both_render_at_the_rate_the_policy_drives_at(
    carla_preset: dict, alpasim_preset: dict
) -> None:
    """10 Hz: the model takes every fifth frame, 500 ms apart."""
    for camera in carla_preset["driver"]["cameras"]:
        assert camera["fps"] == pytest.approx(10.0)
    for camera in alpasim_preset["runtime"]["simulation_config"]["cameras"]:
        assert camera["frame_interval_us"] == driver_preset.CAMERA_INTERVAL_US == 100_000


# -- the driver file ---------------------------------------------------------


def test_the_policy_looks_for_the_cameras_alpasim_renders(alpasim_preset: dict) -> None:
    """The policy's default rig names the CARLA cameras, which no NuRec scene has."""
    rig = alpasim_preset["policy_args"]["rig"]
    assert set(dataset_profile(rig).logical_ids) == set(_alpasim_cameras(alpasim_preset))


def test_the_container_has_the_code_and_the_checkpoint(alpasim_preset: dict) -> None:
    mount, = alpasim_preset["mounts"]
    host, container, _ = mount.split(":")
    assert (_PLUGIN_DIR / host).resolve() == _PLUGIN_DIR.parents[1], "Model/, from the file"
    environment = alpasim_preset["environment"]
    assert environment["AUTOE2E_MODEL_ROOT"] == container
    assert environment["PYTHONPATH"] == f"{container}/plugins/carla_driver"
    assert alpasim_preset["policy_args"]["checkpoint_path"] in alpasim_preset["files"]


def test_the_checkpoint_is_the_one_the_experiment_pins() -> None:
    config = Path(__file__).resolve().parents[2] / "experiment" / "closed-loop" / "config.env"
    assert driver_preset.CHECKPOINT_SHA256 in config.read_text(encoding="utf-8")


def test_alpasim_fills_the_history_before_the_policy_drives(alpasim_preset: dict) -> None:
    simulation = alpasim_preset["runtime"]["simulation_config"]
    assert simulation["force_gt_duration_us"] >= 6_400_000
    assert simulation["skip_driver_during_force_gt"] is True


# -- the command line -------------------------------------------------------


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_TOOLS / "driver_preset.py"), *args],
        capture_output=True, text=True,
    )


def test_a_simulator_the_tool_does_not_know_is_refused() -> None:
    done = _run("nurec", "nuplan")
    assert done.returncode != 0
    assert "invalid choice" in done.stderr


def test_the_carla_preset_is_what_the_acs_package_ships() -> None:
    """The tool and the committed preset must not drift apart."""
    shipped = (
        Path(__file__).resolve().parents[2]
        / "experiment" / "closed-loop-carla" / "src" / "autoe2e_acs"
        / "conf" / "driver" / "autoe2e_nuplan.yaml"
    )
    done = _run("carla", "nuplan")
    assert done.returncode == 0, done.stderr
    assert done.stdout == shipped.read_text(encoding="utf-8")


def test_the_alpasim_driver_file_is_what_the_tool_writes() -> None:
    done = _run("alpasim", "nuplan_nurec")
    assert done.returncode == 0, done.stderr
    shipped = _PLUGIN_DIR / "autoe2e_nuplan_alpasim.yaml"
    assert done.stdout == shipped.read_text(encoding="utf-8")
