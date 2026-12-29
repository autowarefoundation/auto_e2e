"""The CARLA policy's ``map_dir``: how a policy in its own process finds the map.

ACS writes its map to ``driver.map_dir`` and sends only the map's id. The servicer
opens it from the policy's ``map_dir``, and without one hands ``drive`` no map.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "carla_driver"
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

pytest.importorskip("carla_driver_interface", reason="the policy is a BaseDriver of it")

from acs_autoe2e.policy import AutoE2EPolicy  # noqa: E402
from carla_driver_interface.policies import load_policy  # noqa: E402


def test_map_dir_is_a_policy_argument(tmp_path: Path) -> None:
    """``--policy-arg map_dir=...`` reaches the attribute the servicer reads."""
    policy = load_policy(
        "acs_autoe2e.policy:AutoE2EPolicy", checkpoint_path="MOCK", map_dir=str(tmp_path)
    )
    assert policy.map_dir == str(tmp_path)


def test_map_dir_expands_the_home_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shell does not expand ``~`` inside ``--policy-arg map_dir=~/maps``."""
    monkeypatch.setenv("HOME", "/home/someone")
    assert AutoE2EPolicy(map_dir="~/maps").map_dir == "/home/someone/maps"


def test_without_map_dir_the_policy_names_none() -> None:
    """ACS lends its directory only to a policy that names none of its own."""
    assert AutoE2EPolicy().map_dir is None
