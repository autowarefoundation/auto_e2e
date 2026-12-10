# Serving auto_e2e-p150

`tt serve changh95/auto_e2e-p150` starts `python -m uvicorn --lifespan on tt_autoe2e.server.app:app` on port 20000
(or the next free one). Startup downloads the pinned checkpoint (`AutowareFoundation/auto_e2e@881e6a83`,
`models/kitscenes-epoch-5/checkpoint.pt`, CC BY-NC-SA 4.0), builds the device graph and captures its traces; the
server is ready when it logs `Application startup complete`.

## Routes

- `GET /health`, `/v1/health`: `{"status": "ok"}` once warm;
- `GET /info`: model, weights, device (dispatch, grid), serve configuration;
- `POST /predict`: one step of a stream (below); errors: 400 (bad input), 422 (schema), 503 (not ready), 500.

## One step

The model works on a 500 ms grid: call it at 2 Hz per stream. It keeps, per stream, the image features (FPN
pyramids) of the last 7 steps on the device and their projection matrices and ego poses on the host; one stream at
a time (a new `stream.id` restarts the history).

```json
{
  "images": [{"camera": "front", "data": "<base64 PNG/JPEG/.npy>"}, ... 6 cameras],
  "calibration": {"cameras": {"front": {"intrinsics": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                                        "T_ref_from_camera": [[...4x4...]]}, ...}},
  "stream": {"id": "car0", "reset": false, "T_world_from_ego": [[...4x4...]]},
  "inputs": {"format": "npz", "data": "<base64 npz: egomotion_history [256], map_context [14,450,300], route_mask [2,450,300]>"}
}
```

- Cameras: `front, front_left, front_right, rear_left, rear, rear_right`, RGB, any size. The front image is resized
  to 1024 x 1024 (the native-front branch) and its 512 view taken from that with an antialiased bilinear resize; the
  others are resized to 512 x 512 (PIL bilinear, anisotropic), as upstream's KITScenes loader does.
- Calibration: `intrinsics` is K of the image as sent; `T_ref_from_camera` maps the camera's optical frame (x right,
  y down, z forward) to the model's ego frame: x forward, y left, z up, origin 2.1 m above the road (KITScenes'
  reference frame). `{"preset": "synthetic_rig"}` is the rig of the shipped smoke sample.
- Stream: `T_world_from_ego` of this step; the history projections are `P_k inv(T_world_from_ego_k)
  T_world_from_ego_now` for the last 7 steps (current ego points into each past image). `reset` (or a new id) copies
  the current step into all 7 history slots: upstream's behaviour without history.
- Inputs: `egomotion_history` (required) is 64 x [speed m/s, acceleration m/s^2, yaw rate rad/s, curvature 1/m] at
  10 Hz, oldest first, ending 0.1 s before this step; the last acceleration is zeroed (the KITScenes training
  policy). `map_context` / `route_mask` are upstream's navigation rasters (0.4 m/px, ego FLU, rows front -> rear,
  columns left -> right, ego at row 299.5, column 149.5; built from a Lanelet2 map and a route by upstream's
  `navigation` rasterizer); leave them out to run without a map (`map_valid` / `route_valid` false).

## Response

```json
{"model": "auto_e2e-p150", "frame_id": "ego", "num_poses": 64,
 "columns": ["x", "y", "yaw", "speed", "accel", "curvature"],
 "trajectory": [[x, y, yaw, speed, accel, curvature], ... 64 rows at 0.1 s],
 "meta": {"history_steps": 0..7, "stream_id": "...", "reset": true, "map_valid": true, "route_valid": true, "dt_s": 0.1},
 "timing_ms": {...}}
```

`accel` / `curvature` are the model's controls; x, y, yaw, speed their rollout from the last history speed
(upstream's semi-implicit unicycle integration, `training/losses/control_rollout.py`).

## Smoke test

`python3 code/tt_autoe2e/server/smoke_test.py --url http://127.0.0.1:20000 --wait 900` sends the synthetic sample
(`samples/synthetic_drive_*`) and compares the trajectory with its stored upstream fp32 reference (ADE <= 0.1 m,
FDE <= 0.5 m), checks a second step of the stream and a bad request.
