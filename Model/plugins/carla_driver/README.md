# AutoE2E CARLA Driver Plugin

This package lets the AutoE2E reactive policy drive the ego vehicle of an [autoware_carla_scenario](https://pypi.org/project/autoware-carla-scenario/) (ACS) run in CARLA. Use it to run closed-loop scenarios: cut-ins, junctions, adverse weather, and anything else ACS can script.

ACS hands its ego to a policy over AlpaSim's `egodriver` gRPC contract. [`carla-driver-interface`](https://pypi.org/project/carla-driver-interface/) is the policy side of that contract, and `AutoE2EPolicy` is a `BaseDriver` of it. It supports the same checkpoints as the [AlpaSim plugin](../alpasim_driver/README.md): the released reactive BEVFormer T8 checkpoints (`view_fusion_kwargs.architecture == "bevformer_v2_t8"`).

## How it works

```mermaid
graph TD
    ACS[ACS scenario runner + CARLA] -->|camera frames, ego poses, route, map_dir| Policy[AutoE2EPolicy]
    Policy --> Builder[ObservationBuilder]
    Policy --> Map[SceneMap<br/>Lanelet2 + ACS route]
    Builder -->|frames on the 500 ms grid, interpolated poses| Shared[sim_observation<br/>shared with the AlpaSim plugin]
    Map -->|map context, route mask| Shared
    Shared -->|tiles, T8 history, projections, egomotion| Model[AutoE2E]
    Model -->|64 x acceleration, curvature| Rollout[integrate_controls_torch]
    Rollout -->|plan in the rig frame| ACS
    ACS -->|pure pursuit + PID| Ego[ego vehicle]
```

- **`AutoE2EPolicy`** ([`policy.py`](./acs_autoe2e/policy.py)) rebuilds AutoE2E from the `config` in the checkpoint, the way the AlpaSim plugin does.
  - The predicted controls are integrated with the training rollout.
  - The plan is anchored at `t0`, the newest camera time, and re-expressed in the rig frame of the drive's time.
  - ACS tracks the plan with its trajectory follower.
- **`ObservationBuilder`** ([`observation.py`](./acs_autoe2e/observation.py)) builds the model inputs with [`sim_observation`](../../sim_observation), the input contract shared with the [AlpaSim plugin](../alpasim_driver/README.md), so the two simulators cannot drift apart from each other or from training.
  - ACS streams every rendered frame and every tick's ego pose, so the frames 500 ms apart are picked from the stream (within 50 ms, as in training).
  - The egomotion history is 64 rows on a 10 Hz grid, by finite differences of the poses.
  - `map_context` and `route_mask` come from the scenario's Lanelet2 map and the route ACS sends, drawn by the same nuPlan rasterizer as the [AlpaSim plugin](../alpasim_driver/README.md) ([`scene_map.py`](./acs_autoe2e/scene_map.py)). A scenario that sends no map leaves them zero behind closed gates, and the model runs on its camera-only track.
- **Rig** ([`rig.py`](./acs_autoe2e/rig.py)): ACS declares every camera it renders: intrinsics, resolution, and the optical frame in the rig frame (rear axle, x forward, y left, z up).
  - The projections are built from those declarations, so they describe the images CARLA actually rendered.
  - The dataset profile (`nuplan` by default, from the AlpaSim plugin's `configs/calibration`) contributes only the camera slots, the dataset policy and the curvature rule.
- **F-theta cameras** ([`lens.py`](./acs_autoe2e/lens.py)): the Cosmos3 world model ([cosmos3-canvas](https://github.com/hakuturu583/cosmos3-canvas) through carla_canvas) generates NVIDIA's Hyperion cameras through F-theta lenses.
  - A dataset camera that is not declared as a pinhole is drawn as a virtual pinhole, at the dataset's mount, from the F-theta cameras that see it.
  - The model's projections are the virtual camera's, so they stay exact.

## Map and route

ACS writes a map set per town under its `driver.map_dir`, converted from the town's OpenDRIVE, and hands the policy the one its scenario drives. [`scene_map.py`](./acs_autoe2e/scene_map.py) reads that set's Lanelet2 file and draws it with the nuPlan training rasterizer, the same one the AlpaSim plugin draws its scene's map with:

| Input | Built from |
| :--- | :--- |
| `map_context` `[1,14,450,300]` | The road lanelets as nuPlan's drivable-area roadblocks, their bounds and centrelines as the lane features, crosswalk lanelets as crosswalks, `stop_line` ways as stop lines, and the lanelets Autoware tags `turn_direction` as intersections. |
| `route_mask` `[1,2,450,300]` | Channel 0: the lanelets under `SessionState.route_waypoints_in_rig`, with their same-carriageway neighbours, extended along a unique successor to the raster's 120 m and filled in behind the ego from its own travelled path. Channel 1: the route's last waypoint as the mission goal, which ACS rolls forward as the ego drives. |

A policy given no `map_dir` (see [Running a scenario](#running-a-scenario)), a scenario that sends no map, or one whose map cannot be read, leaves both zero with `map_valid = route_valid = False` — the camera-only track, which is what this driver did before.

**The map is read in its `local` frame.** An ACS Lanelet2 file states its geometry twice: as WGS84 on every node, and as `local_x` / `local_y` tags. Only the tags are the frame the ego poses and the route are in — [autoware_carla_scenario#285](https://github.com/autowarefoundation/autoware_carla_scenario/issues/285) — and the WGS84 is a placeholder. Only Autoware's parser reads them, so the file is loaded as `lanelet2.io.load(path, projector, parser="autoware_osm_handler")`, which needs [`simple-lanelet2`](https://github.com/hakuturu583/simple_lanelet2) ≥ 1.4 (a plain wheel; no ROS, no Boost). ACS depends on it already, so a run installed from [`experiment/closed-loop-carla`](../../../experiment/closed-loop-carla)'s lock has it pinned. Its routing graph then gives the topology.

## Driver presets

ACS mounts each camera relative to the vehicle and renders ideal pinholes. [`tools/acs_preset.py`](./tools/acs_preset.py) writes the ACS `driver` preset that renders a dataset rig:

```bash
python tools/acs_preset.py nuplan > autoe2e_nuplan.yaml                                   # six nuPlan pinholes
python tools/acs_preset.py nuplan --cosmos-lenses lenses.jsonl > autoe2e_nuplan_cosmos.yaml  # Hyperion F-theta cameras
```

- **Pinhole preset:** each camera keeps the nuPlan mount and angular field of view. nuPlan's rectified pixels are not square, so the CARLA image keeps the native vertical field of view and is squashed to the model's square tiles, as in training.
- **Cosmos preset:** each Hyperion camera is mounted at the nuPlan camera it stands in for. The lenses are those `python -m cosmos3_canvas.camera <camera> --format json` prints.

The generated presets ship in the ACS package [`experiment/closed-loop-carla`](../../../experiment/closed-loop-carla), which registers them with the `scenario` CLI:

| Preset | Cameras |
| :--- | :--- |
| `driver=autoe2e_nuplan` | The six nuPlan v1.1 cameras, rendered by CARLA |
| `driver=autoe2e_nuplan_cosmos` | Six Hyperion cameras generated by Cosmos3 (`canvas.config=<cosmos3 canvas.yaml>`) |
| `driver=autoe2e_nuplan_cosmos7` | The seven Hyperion cameras of FlashDreams' `--views 7` set, generated by Cosmos3 |

Every preset declares `warmup_s: 7.0`. ACS runs the ego onto its spawn pose for 7 s before the scenario starts, so the 6.4 s egomotion history and the 3.5 s camera history are real when AutoE2E takes over. The policy's output is ignored during the warm-up.

## The simulator is a config choice

This policy and the [AlpaSim plugin](../alpasim_driver/README.md) drive the ego through one contract — AlpaSim's `egodriver` gRPC — and, since both build their model inputs from [`sim_observation`](../../sim_observation), what a run still chooses is which simulator it names. [`tools/driver_preset.py`](./tools/driver_preset.py) writes that choice's driver config, from one rig description and for one policy:

```bash
python tools/driver_preset.py carla   nuplan       > autoe2e_nuplan.yaml   # the ACS preset above
python tools/driver_preset.py alpasim nuplan_nurec --out-dir conf          # the wizard's driver group
```

Both name `acs_autoe2e.policy:AutoE2EPolicy` and place one rig: the same cameras, at the same mounts, spanning the same angles. They differ only in what each simulator needs said — CARLA mounts a camera on the vehicle actor in a left-handed frame, so the mount is mirrored and the rear-axle offset applied; AlpaSim redefines the scene's own cameras as the rig's through `runtime.extra_cameras`, with the profile's exact intrinsics (nuPlan's `fy > fx`, which a field of view alone cannot say). `nuplan_nurec` is `nuplan` renamed onto the NuRec scene cameras, with the same geometry — the ids are the simulator's, the rig is not.

The AlpaSim side runs the policy as that simulator's driver *service*, over the same contract:

```bash
carla-driver-interface alpasim build-image --policy acs_autoe2e.policy:AutoE2EPolicy ...
alpasim-wizard driver=autoe2e_nuplan_nurec 'hydra.searchpath=[file://<conf>]'
```

This is the gRPC path. The in-process plugin (`alpasim_autoe2e`, registered under `alpasim.models`) is a separate driver and is unaffected; [`experiment/closed-loop`](../../../experiment/closed-loop) and its RL loop still use it. What makes one policy enough for both is that the session carries the scene id (`DriveSessionRequest.debug_info.scene_id`), so the policy can build the map and route on either side. **Not run on AlpaSim from here** — the config is generated and checked, not exercised.

## Running a scenario

The policy runs in the AutoE2E environment (Python 3.12) and the scenario runner in the ACS environment. They talk over gRPC.

```bash
# 1. The policy, in the AutoE2E environment
pip install carla-driver-interface 'simple-lanelet2>=1.4'
PYTHONPATH=Model/plugins/carla_driver carla-driver-interface serve \
    --policy acs_autoe2e.policy:AutoE2EPolicy \
    --policy-arg checkpoint_path=/path/to/checkpoint.pt \
    --policy-arg map_dir=/tmp/acs_maps --port 50051

# 2. The scenario, in the ACS environment
cd experiment/closed-loop-carla && uv sync --extra map
uv run --extra map scenario scenario=cut_in/left map=town10hd_opt \
    driver=autoe2e_nuplan driver.address=localhost:50051 \
    driver.map_dir=/tmp/acs_maps
```

`map_dir` is what gives the model the map and the route. ACS writes the map to its `driver.map_dir` and sends only its id, so the policy has to be told the same directory (or a copy of it, on another machine). The policy logs `HD map from ...` once it has read it. Writing the map takes the `map` extra (roadgen); without it the run stops with `converting the map to ['lanelet2'] needs roadgen`. Leave both `map_dir`s and the extra out to run camera-only.

### A batch on the cluster

Many cases at once run as a Flyte `map_task`, one pod per chunk with a CARLA and a GPU of its own — see [`Platform/HowToUseFlyte.md`](../../../Platform/HowToUseFlyte.md#5-closed-loop-batches-in-carla) and [`Platform/pipelines/carla_scenario.py`](../../../Platform/pipelines/carla_scenario.py). The task starts the policy as above but without `map_dir`, so camera-only, in the same container as the scenario runner.

Notes:

- `checkpoint_path=MOCK` drives straight ahead without a model, to test the plumbing. `UNTRAINED` builds the release architecture with random weights.
- Outside this repository, point `AUTOE2E_MODEL_ROOT` at a copy of `Model/`.
- With Cosmos3 cameras, install the `cosmos` extra (`uv sync --extra cosmos`) and pass `canvas.config=<cosmos3 canvas.yaml>`.
- `AUTOE2E_ACS_DEBUG_DIR=<dir>` writes, for every `AUTOE2E_ACS_DEBUG_EVERY`-th prediction (default 10), these files:
  - the camera tiles the model was given;
  - the raw frames ACS sent;
  - the egomotion, the projections and the plan.

## Status

These runs are camera-only: they predate the map and route above, which have not been
driven in a scenario yet.

With the nuPlan Epoch 5 checkpoint, the ego leaves its lane within 2 s of the takeover on the `cut_in/left` scenario. The plan bends right, and the bend grows each step. It does this with CARLA's cameras and with Cosmos3's.

This is the ego-motion feedback described for AlpaSim in [`experiment/closed-loop/RESULTS.md`](../../../experiment/closed-loop/RESULTS.md):

- With the yaw rate and curvature of the egomotion history set to zero, the same inputs give a plan within a few decimetres of straight at 3 s.
- With that change, the scenario passes.

The integration checks that point at the model rather than at this plugin:

- The ego's yaw rate sign matches the dataset's (left positive, rad/s).
- ACS's follower tracks the plan.
- The projections equal the calibration's.
- Mirroring the inputs (images, slots, projections, egomotion) mirrors the plan.
