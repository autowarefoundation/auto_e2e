# How to Use Flyte

The platform registers two workflows. Everything a model needs, from raw data
to registered and evaluated checkpoints, runs through them. The design is in
`Design/single_flyte_pipeline.md`.

| Workflow | Run it when | Reaches Hugging Face |
|---|---|---|
| `wf_acquire_raw_snapshot` | once per dataset revision, to copy upstream data into an S3 raw snapshot | yes, and nothing else does |
| `wf_autoe2e` | for every dataset build, training run, multi-stage step, or evaluation | no |

Both are launched with `Platform/scripts/launch_autoe2e.py` and a JSON run
file under `Platform/scripts/runs/` (gitignored, because it names account
buckets). The launcher prints the typed inputs without `--execute`, so a run
file can be checked before it starts anything.

## 1. Acquire raw data once

A run file for KITScenes train adopts the July Full Run downloads and labels
from S3 instead of the Hub:

```json
{
  "workflow": "wf_acquire_raw_snapshot",
  "inputs": {
    "dataset": "kitscenes",
    "revision": "6fde0034446669e2ed7235e4c7fe323cd23d599d",
    "snapshot_id": "kitscenes-train-20261021",
    "split": "train",
    "datasets_bucket": "<datasets bucket>",
    "recovery_manifest": {"uri": "s3://<checkpoints bucket>/recovery-manifests/24afc76f….json", "version_id": "…", "sha256": "…"},
    "adopt_labels": {"teacher": "openai_compatible", "teacher_model": "nvidia/Cosmos3-Nano", "prompt_version": "action_relevant_reasoning_v3_temporal_front256", "label_stride": 10}
  }
}
```

Without `recovery_manifest`, the workflow downloads the listed `units` (or
the whole SDK split) from the Hub. For nuPlan, pass
`nuplan_source_manifest` instead; the existing receipt-based acquisition runs
and its manifest is returned.

The output is a `ManifestRef` (URI, version id, SHA-256). That reference is
the `source_manifest` of every later `DatasetSpec`.

## 2. Run the pipeline

```json
{
  "workflow": "wf_autoe2e",
  "dataset": {
    "dataset": "kitscenes",
    "source_manifest": {"uri": "…", "version_id": "null", "sha256": "…"},
    "pack_version": "<current_pack_version('kitscenes')>",
    "image_size": 256,
    "unit_limit": 10,
    "reasoning": {"teacher": "openai_compatible", "teacher_model": "nvidia/Cosmos3-Nano", "prompt_version": "action_relevant_reasoning_v3_temporal_front256", "label_stride": 10}
  },
  "training": {"gpu_profile": "ray_1", "stage": "kitscenes_finetune", "epochs": 1, "steps_per_epoch": 8},
  "evaluation": [{"suite": "internal_val"}],
  "runtime": {"datasets_bucket": "…", "checkpoints_bucket": "…", "tracking_url": "https://<mlflow>"}
}
```

`pack_version` must equal `current_pack_version(dataset)` from
`Platform/pipelines/autoe2e_adapters.py`; it changes whenever a pack contract
changes, so stale data is never reused.

What the run does, and what it skips:

| Step | Skipped when |
|---|---|
| plan and resolve the dataset | — |
| label units, pack, publish, commit | the same `DatasetSpec` is already published |
| label one unit | its label set is already committed |
| train on the profile's queue | `training.epochs` is 0 |
| register one LoggedModel per distinct checkpoint | the checkpoint is already registered |
| evaluate each target | — |
| verify lineage | — |

GPU profiles: `ray_1` (one validation GPU, smoke only), `ray_2` (two
validation GPUs), `ray_4` and `ray_8` (p5en Capacity Block). The profile is
the only way to pick a queue; the 4- and 8-GPU tasks read the active block's
end time themselves.

## 3. Multi-stage training

Set `parent` to the previous stage's model version, for example
`{"model_version": "auto-e2e-driving-policy/68"}`, and pick the next
`training.stage`. A bare checkpoint (`{"checkpoint_uri": "s3://…"}`) is
registered as an imported model first, so every stage has a model page.

## 4. Evaluate an existing model

Set `training.epochs` to 0, `parent` to the model version, and list the
evaluation targets. The metrics attach to that model; no new version is made.

## 5. Closed-loop batches in CARLA

A batch of `autoware_carla_scenario` cases runs as a `map_task`, one pod per chunk of
cases, each with a CARLA server of its own and a GPU — the shape ACS gives a SLURM
array, on this cluster ([`Platform/pipelines/carla_scenario.py`](pipelines/carla_scenario.py)):

```bash
pyflyte run --remote Platform/pipelines/carla_scenario.py carla_scenario_batch \
    --name run-1 \
    --checkpoint_path /mnt/acs/checkpoints/epoch5.pt \
    --overrides '["scenario=cut_in/*", "map=town10hd_opt", "driver=autoe2e_nuplan", "+sweep.odd_sample.count=24"]'
```

`prepare` expands and checks the batch and writes its manifest, the fan-out runs the
cases, and `collect` writes `batch_results.json` and records the batch in MLflow. The
workflow returns whether every case passed, so a batch whose scenarios fail is a
result rather than a failed execution.

**What makes a result comparable** is recorded with it, and both halves already
exist rather than being invented here:

- `scenario_config_sha256` — one digest over the batch's prepared cases. ACS's
  manifest holds each case's resolved Hydra config and the sha256 of every file that
  config names, and its worker refuses a case that no longer resolves to what it was
  prepared with; the digest reduces that to one value MLflow can be searched by, and
  the manifest itself is logged beside it.
- `version.*` — the installed `autoware-carla-scenario`, `autoe2e-acs`,
  `carla-driver-interface`, `simple-lanelet2` and CARLA. The image installs the
  scenario side by exporting
  [`experiment/closed-loop-carla/uv.lock`](../experiment/closed-loop-carla/uv.lock),
  not by resolving `>=28.3.3` again, so two batches on one image ran one ACS; the
  export stays in the image at `/workspace/acs-requirements.txt` and is logged too.
- `map.*` — the map the runs **read**, from the `map` record at the head of each
  trajectory log: its name, the source it resolved to
  (`carla-pack:OWNER/REPO/PACK@VERSION` for a content pack, named with the version
  it resolved to, or a ref with the commit it resolved to) and the sha256 of the
  Lanelet2 and OpenDRIVE files themselves. Not the configured `map.pack`: that may
  name a branch, and a branch is resolved again by every task, so a batch can mix
  revisions. `map.revisions` is how many the runs found — anything but 1 means the
  batch is not one result, and is worth looking at before the verdicts are.

A task runs the AutoE2E policy and the scenario runner in its own pod: the policy
serves the egodriver contract on `localhost:50051` and ACS's worker starts and stops
the CARLA beside it. Both want the task's single GPU, so they share one container
([`Platform/docker/carla-scenario/Dockerfile`](docker/carla-scenario/Dockerfile)).

What it needs on the cluster:

| | |
|---|---|
| Node pool | [`k8s/karpenter-nodepools/carla-scenario-nodepool.yaml`](k8s/karpenter-nodepools/carla-scenario-nodepool.yaml) — amd64 (CARLA ships for x86_64 alone), on-demand, `workload-type=carla-scenario` |
| Queue | `carla-scenario-flavor` / `carla-scenario-queue` in [`k8s/kueue-config/kueue-objects.yaml`](k8s/kueue-config/kueue-objects.yaml) |
| Batch volume | [`k8s/carla-scenario-volume.yaml`](k8s/carla-scenario-volume.yaml) — an EFS `ReadWriteMany` claim mounted at `/mnt/acs` in **every** pod, because ACS records the batch's absolute path and the tasks write their results into it while they run. The EFS filesystem itself is not provisioned here. |

Cases that were lost with their task come out as `ERROR`; `scenario-flyte resubmit
/mnt/acs/run-1` records a new submission of them, and the workflow runs over it.

## 6. When something fails

| Message | Meaning |
|---|---|
| `pack_version … is not this code's …` | regenerate the run file's `pack_version` |
| `label set … is being produced by execution …` | another execution holds that unit's claim; wait, or delete the claim object if that execution is dead |
| `… changed` / `… differs` | a stored artifact no longer matches its recorded digest; investigate before rerunning, nothing is rebuilt silently |
| `expected one active auto-e2e-p5en-capacity-block` | buy or wait for a Capacity Block (`Platform/scripts/p5en_capacity_block.py`) |
