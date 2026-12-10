# AutoE2E Tenstorrent Blackhole Backend

Run the AutoE2E Reactive v1.0 model (`AutowareFoundation/auto_e2e`, `kitscenes-epoch-5` / `nuplan-epoch-5`, 79.9 M parameters) on a single **Tenstorrent Blackhole p150** at its **2 Hz real-time cadence (490 ms / 2.04 Hz)**.

## Architecture & Optimizations

This plugin runs the unmodified upstream Reactive v1.0 checkpoint (`strict=True`, no retraining or weight quantization) using bf16 activations with fp32 accumulation:

- **Stateful traced device pipeline (`tt_autoe2e/tt/runner.py`)**: keeps the 7-frame FPN ring on-device and splits execution into `step_img`, `step_bev`, and `step_b` traces with **2 command queues (2CQ)** so geometry tables and the navigation BEV upload asynchronously on `CQ1` overlapped with `CQ0` compute.
- **Custom Blackhole TT-Metal kernels (`tt_autoe2e/tt/kernels/`)**:
  - `msda_cm`: cell-major 4-level spatial cross-attention with fused in-kernel offset/attention projection, in-SFPU 32-column softmax, quad value maps, L3 quad pinning, `FASTLUT` (zero integer divides), and 4-way interleaved `DEST[0..3]` `HiFi2` `bf16×bf16` ELWMUL.
  - `msda_tsa`: fused t1 temporal self-attention with 1-tile-per-head `bf16` L1 projection, precomputed fp32 `const_oa`, in-SFPU 4-way softmax, and `FASTLUT`.
  - `cm_anchors`, `pairmap2`, `img_s2d_tile`: fused anchor + visibility mask, pixel-pair/quad value maps, and wide-row image stem staging.
- **Fast host path (`tt_autoe2e/host/`)**: portable `x86-64-v3` AVX2+OpenMP geometry & BGR bf16 preprocessing (`_cm_geo.cpp`, bit-identical to PyTorch on 5,634 KITScenes geometries, 96 → 4.5 ms/step, with automatic pure-Python fallback) and algebraically folded fp32 GRU planner (`PlannerWeights`, 26 → 3 ms).

## Verified Performance (Single Blackhole p150a)

Measured on 12 held-out KITScenes Multimodal val scenes (626 steps, stateful stream) vs upstream PyTorch on an RTX 5090:

| Metric | Tenstorrent Blackhole p150 | Upstream CUDA bf16 autocast | Upstream CUDA fp32 |
| --- | ---: | ---: | ---: |
| Controls rel L2 vs fp32 (median / p95) | **1.16% / 4.73%** | 1.40% / 5.08% | — |
| Trajectory distance vs fp32 @ 1 / 3 / 5 s (median) | **1.6 mm / 1.3 cm / 4.2 cm** | 4.0 mm / 3.6 cm / 10.3 cm | — |
| ADE vs logged path @ 1 / 3 / 5 s (m) | **0.136 / 0.708 / 1.814** | 0.137 / 0.714 / 1.827 | 0.137 / 0.708 / 1.815 |
| Device compute / Streaming API latency | **470 ms / 490 ms (2.04 Hz)** | 3,262 ms (0.31 Hz, stock PyTorch) | 2,986 ms (TF32) / 3,224 ms |

## Usage

### Option 1: Prebuilt Container + HTTP Client (no `tt-metal` install needed)

Start the prebuilt Blackhole container package:

```bash
tt serve changh95/auto_e2e-p150
```

Then call it directly from this repository using `TenstorrentHttpClient` or `TenstorrentPolicy`:

```python
import numpy as np
from tt_autoe2e.client import TenstorrentPolicy

with TenstorrentPolicy(server_url="http://127.0.0.1:20000") as policy:
    pred = policy.predict(
        images={
            "front": front_rgb,
            "front_left": fl_rgb,
            "front_right": fr_rgb,
            "rear_left": rl_rgb,
            "rear": rear_rgb,
            "rear_right": rr_rgb,
        },
        calibration={"preset": "synthetic_rig"},
        egomotion_history=np.zeros((64, 4), dtype=np.float32),
        reset=True,
    )
    print(pred.controls.shape, pred.trajectory.shape, pred.timing_ms)
```

### Option 2: Native On-Chip Execution (`tt-nn`)

On a Tenstorrent Blackhole p150 host with `tt-metal` (built with the two patches in `patches/`):

```bash
# Optional: compile the portable AVX2 host geometry/preprocessing accelerator
g++ -O3 -march=x86-64-v3 -ffp-contract=off -fopenmp -shared -fPIC -std=c++17 \
    Model/plugins/tenstorrent/tt_autoe2e/host/_cm_geo.cpp \
    -o Model/plugins/tenstorrent/tt_autoe2e/host/_cm_geo.so

PYTHONPATH=Model/plugins/tenstorrent python -m uvicorn \
    --host 0.0.0.0 --port 20000 --lifespan on tt_autoe2e.server.app:app
```

Or invoke directly in Python:

```python
from tt_autoe2e.client import TenstorrentPolicy

with TenstorrentPolicy(weights="/path/to/auto_e2e_checkpoint_dir") as policy:
    pred = policy.predict(...)
```

## License

- All plugin code, TT-Metal kernels, host accelerators, and patches: **Apache-2.0**.
- Model checkpoints (`AutowareFoundation/auto_e2e`) are downloaded separately at runtime and remain governed by their upstream license (**CC BY-NC-SA 4.0**).
