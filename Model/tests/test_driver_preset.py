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
def alpasim_preset(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("alpasim")
    written = driver_preset.alpasim_preset(ALPASIM_RIG, out, model_root="/host/Model")
    return {
        path.stem.replace(f"autoe2e_{ALPASIM_RIG}", "").lstrip("_") or "group":
        yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in written
    }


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
    assert alpasim_preset["group"]["policy"] == driver_preset.POLICY
    command = " ".join(alpasim_preset["service"]["services"]["driver"]["command"])
    assert f"--policy {driver_preset.POLICY}" in command
    # ACS dials the policy rather than starting it, so the preset names no policy;
    # the comment that tells you how to start it does.
    assert carla_preset["driver"]["policy_timestep_s"] == 0.1


def test_the_alpasim_driver_is_served_in_alpasim_mode(alpasim_preset: dict) -> None:
    command = alpasim_preset["service"]["services"]["driver"]["command"]
    assert any("serve --mode alpasim" in part for part in command)
    assert any("{port}" in part for part in command), "the wizard fills the port in"


# -- one rig, whichever simulator -------------------------------------------


def _carla_cameras(preset: dict) -> dict[str, dict]:
    return {camera["logical_id"]: camera for camera in preset["driver"]["cameras"]}


def _alpasim_cameras(preset: dict) -> dict[str, dict]:
    return {
        camera["logical_id"]: camera
        for camera in preset["service"]["runtime"]["extra_cameras"]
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
    assert alpasim_preset["service"]["runtime"]["extra_cameras"] == expected


def test_both_render_at_the_rate_the_policy_drives_at(
    carla_preset: dict, alpasim_preset: dict
) -> None:
    """10 Hz: the model takes every fifth frame, 500 ms apart."""
    for camera in carla_preset["driver"]["cameras"]:
        assert camera["fps"] == pytest.approx(10.0)
    for camera in alpasim_preset["service"]["runtime"]["simulation_config"]["cameras"]:
        assert camera["frame_interval_us"] == driver_preset.CAMERA_INTERVAL_US == 100_000


# -- the config group -------------------------------------------------------


def test_the_alpasim_group_is_selected_as_driver(alpasim_preset: dict) -> None:
    group = alpasim_preset["group"]
    assert group["defaults"][0] == f"autoe2e_{ALPASIM_RIG}_service"
    assert group["policy_args"]["checkpoint_path"] == driver_preset.DEFAULT_CHECKPOINT


def test_the_driver_image_can_reach_the_model(alpasim_preset: dict) -> None:
    service = alpasim_preset["service"]["services"]["driver"]
    assert f"AUTOE2E_MODEL_ROOT={driver_preset.MODEL_ROOT}" in service["environments"]
    assert any(
        volume.startswith("/host/Model:") and driver_preset.MODEL_ROOT in volume
        for volume in service["volumes"]
    )


def test_the_driver_can_import_the_policy_and_read_the_checkpoint(
    alpasim_preset: dict,
) -> None:
    service = alpasim_preset["service"]["services"]["driver"]
    assert f"PYTHONPATH={driver_preset.MODEL_ROOT}/plugins/carla_driver" in service["environments"]
    assert "${defines.drivers}:/mnt/drivers" in service["volumes"]
    assert driver_preset.DEFAULT_CHECKPOINT.startswith("/mnt/drivers/")


def test_the_policy_looks_for_the_cameras_alpasim_renders(alpasim_preset: dict) -> None:
    """The policy's default rig names the CARLA cameras, which no NuRec scene has."""
    rig = alpasim_preset["group"]["policy_args"]["rig"]
    assert set(dataset_profile(rig).logical_ids) == set(_alpasim_cameras(alpasim_preset))
    command = " ".join(alpasim_preset["service"]["services"]["driver"]["command"])
    assert f'rig="{rig}"' in command


def test_alpasim_fills_the_history_before_the_policy_drives(alpasim_preset: dict) -> None:
    simulation = alpasim_preset["service"]["runtime"]["simulation_config"]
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


def test_alpasim_needs_somewhere_to_write_its_group() -> None:
    done = _run("alpasim", "nuplan_nurec")
    assert done.returncode != 0
    assert "--out-dir" in done.stderr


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
