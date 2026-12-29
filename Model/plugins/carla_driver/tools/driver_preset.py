"""One driver preset, for whichever simulator a run names.

AutoE2E drives the ego of both simulators through one contract -- alpasim's
``egodriver`` gRPC -- and, since both plugins build their model inputs from
:mod:`sim_observation`, what a run still chooses is which simulator it names. This
writes that choice's driver config, from one rig description and for one policy::

    python tools/driver_preset.py carla   nuplan       > autoe2e_nuplan.yaml
    python tools/driver_preset.py alpasim nuplan_nurec --out-dir conf

Both name ``acs_autoe2e.policy:AutoE2EPolicy`` and place one rig: the cameras of
the dataset profile, at their mounts, each spanning its own angular field of view.
The two differ only in what each simulator needs said:

* **carla** writes the ACS ``driver=<name>`` preset (:mod:`.acs_preset`): CARLA
  mounts a camera relative to the vehicle actor in a left-handed frame, so the
  mount is mirrored and the rear-axle offset applied.
* **alpasim** writes the wizard's ``driver=<name>`` group, which runs the policy
  as alpasim's driver *service* over the same contract
  (``carla-driver-interface alpasim wizard-config``), and redefines the scene's
  cameras as the rig's through ``runtime.extra_cameras``. The ids must be the
  scene's own, which is what the ``nuplan_nurec`` profile is: ``nuplan`` renamed
  onto the NuRec cameras, with the same geometry.

The alpasim side needs an image that serves the policy; build one with
``carla-driver-interface alpasim build-image`` (``--image`` names it here). The
in-process plugin (``alpasim_autoe2e``) is a separate driver and is not affected:
this is the gRPC path, which lets one policy serve both simulators.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import acs_autoe2e  # noqa: E402,F401  (puts Model/ and the AlpaSim plugin on sys.path)
from acs_autoe2e.rig import dataset_profile  # noqa: E402
from acs_preset import (  # noqa: E402
    DEFAULT_VEHICLE,
    DEFAULT_WHEELBASE_M,
    body_rpy,
    horizontal_fov_deg,
    preset_yaml,
)

POLICY = "acs_autoe2e.policy:AutoE2EPolicy"
"""The one policy, whichever simulator runs it."""

SIMULATORS = ("carla", "alpasim")

DEFAULT_IMAGE = "autoe2e-driver:latest"
DEFAULT_CHECKPOINT = "/mnt/drivers/autoe2e/checkpoint.pt"
MODEL_ROOT = "/opt/autoe2e/Model"
"""Where the driver image holds ``Model/``; the policy imports it from there."""
DRIVERS_VOLUME = "${defines.drivers}:/mnt/drivers"
"""AlpaSim's own mount of its drivers directory, where the checkpoint is."""
WARMUP_US = 7_000_000
"""The ego follows the recording this long, as with the in-process plugin: the
model needs 6.4 s of egomotion and 3.5 s of frames before it can plan."""

CAMERA_INTERVAL_US = 100_000
"""The ego is driven at 10 Hz; the model takes every fifth frame (500 ms apart)."""


def alpasim_cameras(profile) -> tuple[list, list]:
    """The scene's cameras redefined as the profile's, for alpasim's renderer.

    One :class:`CameraOverride` and one :class:`PinholeCamera` per camera: the
    first gives the rendered image its size and rate, the second its pose and
    angular field of view, in the rig frame alpasim reads (x forward, y left,
    z up; right-handed).
    """
    from carla_driver_interface.alpasim import CameraOverride, PinholeCamera

    overrides, pinholes = [], []
    for camera in profile.cameras:
        width, height = camera.image_size_wh
        roll, pitch, yaw = body_rpy(camera.camera_to_reference)
        overrides.append(
            CameraOverride(
                logical_id=camera.logical_id,
                width=int(width),
                height=int(height),
                frame_interval_us=CAMERA_INTERVAL_US,
            )
        )
        pinholes.append(
            PinholeCamera(
                logical_id=camera.logical_id,
                hfov_deg=horizontal_fov_deg(camera.intrinsic, width),
                position_m=(
                    float(camera.camera_to_reference[0, 3]),
                    float(camera.camera_to_reference[1, 3]),
                    float(camera.camera_to_reference[2, 3]),
                ),
                rpy_deg=(
                    float(np.degrees(roll)),
                    float(np.degrees(pitch)),
                    float(np.degrees(yaw)),
                ),
            )
        )
    return overrides, pinholes


def exact_extra_cameras(profile) -> list[dict]:
    """``runtime.extra_cameras`` with the profile's own intrinsics.

    A hfov and a resolution give square pixels and a centred principal point; a
    dataset's rectified camera has neither (nuPlan's ``fy > fx``). The model's
    projections are the profile's, so the rendered geometry must be too. The
    entries are the AlpaSim plugin's own
    (``alpasim_driver/tools/profile_to_extra_cameras.py``), so a rig rendered
    through this preset is the rig that tool has always rendered.
    """
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "alpasim_driver" / "tools")
    )
    from profile_to_extra_cameras import extra_cameras

    return extra_cameras(
        {
            "cameras": [
                {
                    "logical_id": camera.logical_id,
                    "camera_to_reference": np.asarray(camera.camera_to_reference).tolist(),
                    "intrinsic": np.asarray(camera.intrinsic).tolist(),
                    "image_size_wh": list(camera.image_size_wh),
                }
                for camera in profile.cameras
            ]
        }
    )


def alpasim_preset(
    rig: str,
    out_dir: Path,
    *,
    name: str | None = None,
    image: str = DEFAULT_IMAGE,
    checkpoint: str = DEFAULT_CHECKPOINT,
    model_root: str | None = None,
) -> list[Path]:
    """Write the wizard's ``driver=<name>`` group, and return the files written."""
    import yaml
    from carla_driver_interface.alpasim import WizardDriverConfig, write_wizard_config

    profile = dataset_profile(rig)
    name = name or f"autoe2e_{profile.name}"
    overrides, pinholes = alpasim_cameras(profile)
    volumes = [DRIVERS_VOLUME]
    if model_root:
        volumes.append(f"{model_root}:{MODEL_ROOT}:ro")
    written = write_wizard_config(
        WizardDriverConfig(
            name=name,
            image=image,
            policy=POLICY,
            # The policy finds its cameras by the rig's ids, which are the scene's here.
            policy_args={"checkpoint_path": checkpoint, "rig": rig},
            volumes=volumes,
            environment={
                "AUTOE2E_MODEL_ROOT": MODEL_ROOT,
                "PYTHONPATH": f"{MODEL_ROOT}/plugins/carla_driver",
            },
            cameras=overrides,
            pinholes=pinholes,
        ),
        out_dir,
    )
    # The generated extra_cameras are a hfov's: square pixels, centred principal
    # point. Replace them with the profile's own, which is what the model projects.
    service, = [path for path in written if path.name.endswith("_service.yaml")]
    document = yaml.safe_load(service.read_text(encoding="utf-8"))
    # Through JSON: the entries carry numpy scalars, which are floats to Python and
    # to JSON but not to yaml.safe_dump, which looks the type up exactly.
    document["runtime"]["extra_cameras"] = json.loads(
        json.dumps(exact_extra_cameras(profile))
    )
    document["runtime"]["simulation_config"].update(
        force_gt_duration_us=WARMUP_US, skip_driver_during_force_gt=True
    )
    service.write_text(
        f"# @package _global_\n"
        f"# AutoE2E driving the ego with the {profile.name} rig, generated by\n"
        f"# Model/plugins/carla_driver/tools/driver_preset.py in autowarefoundation/auto_e2e.\n"
        f"# The same policy and the same rig as the ACS preset of this profile.\n"
        + yaml.safe_dump(document, sort_keys=False),
        encoding="utf-8",
    )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("simulator", choices=SIMULATORS, help="which simulator runs it")
    parser.add_argument("rig", help="a shipped profile (nuplan, nuplan_nurec, ...) or a file")
    parser.add_argument("--name", help="the driver config's name; default autoe2e_<profile>")
    parser.add_argument("--out-dir", type=Path, help="alpasim: where to write the group")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="alpasim: the driver image")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="in the container")
    parser.add_argument("--model-root", help="alpasim: host Model/ to mount into the image")
    parser.add_argument("--vehicle", default=DEFAULT_VEHICLE, help="carla: the ego actor")
    parser.add_argument("--wheelbase", type=float, default=DEFAULT_WHEELBASE_M)
    parser.add_argument(
        "--rear-axle-x", type=float, default=None,
        help="carla: rear axle x in the actor frame (default: -wheelbase / 2)",
    )
    parser.add_argument("--cosmos-lenses", type=Path, help="carla: Hyperion lenses, one per line")
    args = parser.parse_args()

    if args.simulator == "carla":
        lenses = (
            [json.loads(line) for line in args.cosmos_lenses.read_text().splitlines() if line.strip()]
            if args.cosmos_lenses
            else None
        )
        rear_axle_x = (
            args.rear_axle_x if args.rear_axle_x is not None else -args.wheelbase / 2.0
        )
        sys.stdout.write(
            preset_yaml(
                args.rig,
                vehicle=args.vehicle,
                rear_axle_x=rear_axle_x,
                wheelbase=args.wheelbase,
                fps=10.0,
                warmup_s=7.0,
                cosmos_lenses=lenses,
            )
        )
        return

    if args.out_dir is None:
        parser.error("alpasim writes a config group: give --out-dir")
    for path in alpasim_preset(
        args.rig,
        args.out_dir,
        name=args.name,
        image=args.image,
        checkpoint=args.checkpoint,
        model_root=args.model_root,
    ):
        print(path)


if __name__ == "__main__":
    main()
