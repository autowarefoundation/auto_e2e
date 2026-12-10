#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke test of a running AutoE2E server (standard library only; any Python 3.9+, no numpy).

    python3 code/tt_autoe2e/server/smoke_test.py --url http://127.0.0.1:20000 --wait 900
    # a served container package (what tt-model's container smoke runs):
    python3 code/tt_autoe2e/server/smoke_test.py --url ... --manifest <out>/<pkg>/tt_kernel_manifest.json

Checks (all failures collected; prints ONE line ``PASS ...`` / ``FAIL ...``, exit code 0 / 1):
  * ``/health`` ``ok`` (waiting up to ``--wait`` s), ``/info`` and ``/v1/models`` answer; ``/info`` reports ETH
    dispatch and the 12x10 grid; with ``--manifest``, what the package pins for the serve profile;
  * ``POST /predict`` of the shipped synthetic sample (``samples/synthetic_drive_*``: 6 cameras of a synthetic rig,
    ``calibration`` preset ``synthetic_rig``, navigation rasters and ego history) on a reset stream answers 200 and
    its trajectory agrees with the stored upstream fp32 reference (``samples/synthetic_drive.reference.json``)
    within :data:`GATES`;
  * a second call on the same stream answers with ``meta.history_steps`` 1;
  * a malformed request answers 400.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ttaw" / "server"))
import client as ttaw_client  # noqa: E402  (stdlib-only modules of the vendored ttaw)
import smoke as ttaw_smoke  # noqa: E402

SAMPLES = HERE.parent / "samples"
CAMERAS = ("front", "front_left", "front_right", "rear_left", "rear", "rear_right")
# the trajectory (x, y over 64 steps of 0.1 s) against the upstream fp32 reference of the same arrays
GATES = {"max_ade": 0.1, "max_fde": 0.5}


def request(reset: bool):
    return ttaw_client.build_request(images=[f"{n}={SAMPLES / f'synthetic_drive_{n}.png'}" for n in CAMERAS],
                                     calib_preset="synthetic_rig", inputs=str(SAMPLES / "synthetic_drive.inputs.npz"),
                                     stream_id="smoke", reset=reset)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=0)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    fails = []
    health = ttaw_client.wait_ready(args.url, wait_s=args.wait)
    if (health or {}).get("status") != "ok":
        print(ttaw_client.smoke_line("auto_e2e-p150", "not ready", [f"/health: {health}"]))
        return 1
    info, more = ttaw_client.check_service(args.url, expect_dispatch="eth", expect_grid="12x10")
    fails += more
    if args.manifest:
        pinned = ttaw_smoke.pinned_config(args.manifest, args.profile)
        fails += ttaw_smoke.check_pinned(info, pinned, "AUTOE2E")
    code, body = ttaw_client.post(args.url, request(True))
    metrics = {}
    if code != 200:
        fails.append(f"/predict: HTTP {code}: {str(body)[:300]}")
        body = {}
    else:
        ref = json.loads((SAMPLES / "synthetic_drive.reference.json").read_text())
        metrics, more = ttaw_smoke.compare_with_reference(body, ref, gates=GATES)
        fails += more
        code2, body2 = ttaw_client.post(args.url, request(False))
        steps = ((body2 or {}).get("meta") or {}).get("history_steps") if code2 == 200 else None
        if code2 != 200:
            fails.append(f"/predict (2nd step): HTTP {code2}: {str(body2)[:200]}")
        elif steps != 1:
            fails.append(f"2nd step: meta.history_steps {steps}, expected 1")
    f = ttaw_client.check_bad_request(args.url)
    if f:
        fails.append(f)
    if args.out:
        Path(args.out).write_text(json.dumps({"info": info, "body": body, "metrics": metrics, "failures": fails},
                                             indent=1, default=str))
    m = metrics.get("trajectory", {}) if isinstance(metrics, dict) else {}
    summary = f"ade={m.get('ade', float('nan')):.4f} fde={m.get('fde', float('nan')):.4f}" if m else "no trajectory"
    print(ttaw_client.smoke_line("auto_e2e-p150", summary, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
