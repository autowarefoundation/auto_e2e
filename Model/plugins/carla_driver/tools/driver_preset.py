"""One driver preset, for whichever simulator a run names.

AutoE2E drives the ego of both simulators through one contract -- alpasim's
``egodriver`` gRPC -- and, since both plugins build their model inputs from
:mod:`sim_observation`, what a run still chooses is which simulator it names. This
writes that choice's driver config, from one rig description and for one policy::

    python tools/driver_preset.py carla   nuplan       > autoe2e_nuplan.yaml
    python tools/driver_preset.py alpasim nuplan_nurec > autoe2e_nuplan_alpasim.yaml

Both name ``acs_autoe2e.policy:AutoE2EPolicy`` and place one rig: the cameras of
the dataset profile, at their mounts, each spanning its own angular field of view.
The two differ only in what each simulator needs said:

* **carla** writes the ACS ``driver=<name>`` preset (:mod:`.acs_preset`): CARLA
  mounts a camera relative to the vehicle actor in a left-handed frame, so the
  mount is mirrored and the rear-axle offset applied.
* **alpasim** writes the driver file of ``carla-driver-interface alpasim run``, which runs the
  policy as alpasim's driver *service* over the same contract: what its image
  needs, the checkpoint, and the scene's cameras redefined as the rig's through
  ``runtime.extra_cameras``. The ids must be the scene's own, which is what the
  ``nuplan_nurec`` profile is: ``nuplan`` renamed onto the NuRec cameras, with the
  same geometry.

The in-process plugin (``alpasim_autoe2e``) is a separate driver and is not affected:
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
    body_rpy,  # noqa: F401  (tests/test_driver_preset.py)
    horizontal_fov_deg,  # noqa: F401  (tests/test_driver_preset.py)
    preset_yaml,
)

POLICY = "acs_autoe2e.policy:AutoE2EPolicy"
"""The one policy, whichever simulator runs it."""

SIMULATORS = ("carla", "alpasim")

MODEL_ROOT = "/opt/autoe2e/Model"
"""Where the driver container has ``Model/``; the policy imports it from there."""
CHECKPOINT = "/opt/autoe2e/nuplan-epoch-5.pt"
CHECKPOINT_URL = (
    "https://huggingface.co/AutowareFoundation/auto_e2e/resolve/main/"
    "models/nuplan-epoch-5/checkpoint.pt"
)
CHECKPOINT_SHA256 = "ca8b43d7a777d6fd9195bb253d1452f3cd645f7aab3bd0e36b1f74ffb31df29b"
"""The one ``experiment/closed-loop/config.env`` pins."""
TORCHVISION = "torchvision==0.22.1"
"""The release for ``requirements.txt``'s torch, which does not pin it itself."""
WARMUP_US = 7_000_000
"""The ego follows the recording this long, as with the in-process plugin: the
model needs 6.4 s of egomotion and 3.5 s of frames before it can plan."""

CAMERA_INTERVAL_US = 100_000
"""The ego is driven at 10 Hz; the model takes every fifth frame (500 ms apart)."""


def _pin(package: str) -> str:
    """``requirements.txt``'s line for *package*."""
    requirements = Path(__file__).resolve().parents[4] / "requirements.txt"
    line, = [text for text in requirements.read_text(encoding="utf-8").splitlines()
             if text.startswith(f"{package}==")]
    return line.strip()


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


def alpasim_driver_file(rig: str, *, checkpoint: str = CHECKPOINT) -> str:
    """The driver file ``carla-driver-interface alpasim run`` reads: image, checkpoint, cameras."""
    import yaml

    profile = dataset_profile(rig)
    document = {
        "policy": POLICY,
        # The policy finds its cameras by the rig's ids, which are the scene's here.
        "policy_args": {"checkpoint_path": checkpoint, "rig": rig},
        "install": [_pin(name) for name in ("torch", "timm", "numpy", "scipy", "pillow")] + [TORCHVISION],
        # Relative to the file, in Model/plugins/carla_driver: Model/ itself.
        "mounts": [f"../..:{MODEL_ROOT}:ro"],
        "environment": {
            "AUTOE2E_MODEL_ROOT": MODEL_ROOT,
            "PYTHONPATH": f"{MODEL_ROOT}/plugins/carla_driver",
        },
        "files": {CHECKPOINT: {"url": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256}},
        "runtime": {
            "simulation_config": {
                "force_gt_duration_us": WARMUP_US,
                "skip_driver_during_force_gt": True,
                # The hood mask is the recorded vehicle's, for its own cameras.
                "ego_mask_rig_config_id": None,
                "cameras": [
                    {
                        "logical_id": camera.logical_id,
                        "width": int(camera.image_size_wh[0]),
                        "height": int(camera.image_size_wh[1]),
                        "frame_interval_us": CAMERA_INTERVAL_US,
                        "shutter_duration_us": 30_000,
                    }
                    for camera in profile.cameras
                ],
            },
            # Through JSON: numpy scalars are floats to it, but not to yaml.safe_dump.
            "extra_cameras": json.loads(json.dumps(exact_extra_cameras(profile))),
        },
    }
    return (
        f"# AutoE2E driving the {profile.name} rig in AlpaSim, with carla-driver-interface:\n"
        "#   uvx carla-driver-interface alpasim run <this file>\n"
        "# Generated by Model/plugins/carla_driver/tools/driver_preset.py; do not edit.\n"
        + yaml.safe_dump(document, sort_keys=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("simulator", choices=SIMULATORS, help="which simulator runs it")
    parser.add_argument("rig", help="a shipped profile (nuplan, nuplan_nurec, ...) or a file")
    parser.add_argument("--checkpoint", default=CHECKPOINT, help="alpasim: in the container, or MOCK")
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

    sys.stdout.write(alpasim_driver_file(args.rig, checkpoint=args.checkpoint))


if __name__ == "__main__":
    main()
