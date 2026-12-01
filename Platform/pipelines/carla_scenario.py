"""Flyte tasks for closed-loop AutoE2E batches in CARLA, through autoware_carla_scenario.

ACS fans a batch out over a SLURM array; on this platform the same batch runs as a
``map_task``, one pod per chunk of cases, each with a CARLA of its own and a GPU.
ACS supports that directly (``launcher=flyte``, ``scenario-flyte``) and leaves the
workflow to the platform that runs it, which is this module.

The shape of a batch:

1. :func:`prepare` runs ``scenario --multirun ... launcher=flyte``, which expands,
   labels, builds and checks the batch and writes its manifest and first submission
   without submitting anything, then asks ``scenario-flyte tasks`` what to map over.
2. :func:`run_task` runs one task's cases. The AutoE2E policy and the scenario runner
   are two processes in two environments that talk over gRPC, so the task starts the
   policy server, waits for its port, and runs ``scenario-flyte run-task`` against it;
   ACS's worker starts and stops the CARLA.
3. :func:`collect` runs ``scenario-flyte collect``, which writes ``batch_results.json``
   and says whether every case passed, and records the batch in MLflow.

Every pod mounts the batch directory at the same path (:data:`BATCH_ROOT`, an EFS
volume through ``Platform/k8s/carla-scenario-volume.yaml``): the manifest records the
batch's absolute path, and the tasks write their results into it as SLURM's nodes do
on shared storage.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, List, NamedTuple

from flytekit import Resources, dynamic, map_task, task, workflow

ECR_PREFIX = os.environ.get(
    "ECR_PREFIX", "381491877296.dkr.ecr.us-west-2.amazonaws.com"
)
SCENARIO_IMAGE = os.environ.get(
    "AUTO_E2E_CARLA_SCENARIO_IMAGE",
    f"{ECR_PREFIX}/auto-e2e/carla-scenario:latest",
)
MLFLOW_URI = "http://mlflow.mlflow.svc.cluster.local:5000"

BATCH_ROOT = os.environ.get("AUTO_E2E_CARLA_BATCH_ROOT", "/mnt/acs")
"""Where every pod of a batch mounts the shared volume the batch lives on."""

WORKLOAD_TYPE = "carla-scenario"
"""The node pool and Kueue flavor the GPU tasks run on."""

POLICY_PORT = 50051
"""The port the policy serves the egodriver contract on, inside the task's pod."""

POLICY_READY_TIMEOUT_S = 600.0
"""How long to wait for the policy to load its checkpoint and listen."""

POLICY_STOP_TIMEOUT_S = 30.0

LOCKED_REQUIREMENTS = "/workspace/acs-requirements.txt"
"""What the task image was built from: ``uv export`` of the closed-loop lock."""

TRAJECTORY_SUFFIX = ".trajectory.jsonl"
"""ACS names a run's trajectory log ``{stem}.trajectory.jsonl``."""

_MAP_RECORD_SEARCH_LINES = 8
"""A trajectory log's ``map`` record is its second line; a few more to spare."""

_PARAM_VALUE_LIMIT = 500
"""MLflow refuses a longer parameter value."""

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
_CHECKPOINT_RE = re.compile(r"^(MOCK|UNTRAINED|/[^\s;|&]*\.pt)$")


class BatchPlan(NamedTuple):
    """What :func:`prepare` found to map over, as a task's named outputs.

    A named tuple is an output here and never an input: flytekit turns one into
    several outputs, but refuses a tuple as a task's input type.
    """

    tasks: List[int]
    cases: int
    submission: int


def _batch_dir(name: str) -> str:
    """The batch's directory, refusing a name that is not one path element."""
    if not _NAME_RE.match(name):
        raise ValueError(
            f"batch name {name!r} must be a single path element of letters, digits, "
            "'.', '_' or '-'"
        )
    return f"{BATCH_ROOT}/{name}"


def _run(command: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """Run a command, with the whole command line in the failure."""
    printed = " ".join(shlex.quote(part) for part in command)
    try:
        return subprocess.run(command, check=True, **kwargs)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{printed} exited {error.returncode}") from error


def _shared_volume_pod_template(gpu: bool):
    """The batch volume, and for a GPU task its node pool and toleration."""
    from flytekit import PodTemplate
    from kubernetes.client import (
        V1Container,
        V1EmptyDirVolumeSource,
        V1PersistentVolumeClaimVolumeSource,
        V1PodSpec,
        V1Toleration,
        V1Volume,
        V1VolumeMount,
    )

    mounts = [V1VolumeMount(name="acs-batches", mount_path=BATCH_ROOT)]
    volumes = [
        V1Volume(
            name="acs-batches",
            persistent_volume_claim=V1PersistentVolumeClaimVolumeSource(
                claim_name="acs-batches"
            ),
        )
    ]
    node_selector = {}
    tolerations = []
    if gpu:
        # CARLA renders off-screen through Vulkan and runs on x86_64 alone.
        node_selector = {"workload-type": WORKLOAD_TYPE, "kubernetes.io/arch": "amd64"}
        tolerations = [
            V1Toleration(key="nvidia.com/gpu", operator="Exists", effect="NoSchedule")
        ]
        # CARLA and the policy both want more than the default 64 MB of /dev/shm.
        mounts.append(V1VolumeMount(name="dshm", mount_path="/dev/shm"))
        volumes.append(
            V1Volume(
                name="dshm",
                empty_dir=V1EmptyDirVolumeSource(medium="Memory", size_limit="8Gi"),
            )
        )
    return PodTemplate(
        annotations={"karpenter.sh/do-not-disrupt": "true"},
        primary_container_name="primary",
        pod_spec=V1PodSpec(
            node_selector=node_selector,
            tolerations=tolerations,
            containers=[V1Container(name="primary", volume_mounts=mounts)],
            volumes=volumes,
        ),
    )


@task(
    container_image=SCENARIO_IMAGE,
    requests=Resources(cpu="2", mem="4Gi"),
    limits=Resources(cpu="2", mem="8Gi"),
    pod_template=_shared_volume_pod_template(gpu=False),
    environment={"AUTO_E2E_TASK_IMAGE": SCENARIO_IMAGE},
)
def prepare(name: str, overrides: List[str]) -> BatchPlan:
    """Expand and check the batch, and return the tasks to map over.

    ``overrides`` are the batch's Hydra overrides, the ones a local run passes after
    ``scenario --multirun`` (``scenario=cut_in/*``, ``driver=autoe2e_nuplan``, ...).
    ``launcher=flyte`` and the sweep directory are this workflow's, so they are
    refused here rather than silently overridden.
    """
    batch_dir = _batch_dir(name)
    for override in overrides:
        key = override.split("=", 1)[0].lstrip("+~")
        if key in {"launcher", "hydra.sweep.dir"}:
            raise ValueError(f"{key} is the workflow's to set, not the batch's: {override!r}")
    _run(
        ["scenario", "--multirun", *overrides, "launcher=flyte",
         f"hydra.sweep.dir={batch_dir}"]
    )
    plan = _run(
        ["scenario-flyte", "tasks", batch_dir], capture_output=True, text=True
    )
    printed = json.loads(plan.stdout)
    return BatchPlan(
        tasks=[int(index) for index in printed["tasks"]],
        cases=int(printed["cases"]),
        submission=int(printed["submission"]),
    )


def _policy_command(checkpoint_path: str, port: int) -> List[str]:
    """The AutoE2E policy server, as the plugin's README starts it."""
    if not _CHECKPOINT_RE.match(checkpoint_path):
        raise ValueError(
            f"checkpoint {checkpoint_path!r} must be an absolute .pt path, or the "
            "MOCK or UNTRAINED stand-in"
        )
    return [
        "carla-driver-interface", "serve",
        "--policy", "acs_autoe2e.policy:AutoE2EPolicy",
        "--policy-arg", f"checkpoint_path={checkpoint_path}",
        "--port", str(port),
    ]


def _wait_for_port(process: subprocess.Popen, port: int, timeout_s: float) -> None:
    """Wait until the policy listens, or it dies, or the time is up."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"the AutoE2E policy exited {process.returncode} before it listened "
                f"on port {port}"
            )
        with socket.socket() as probe:
            probe.settimeout(1.0)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(1.0)
    raise RuntimeError(
        f"the AutoE2E policy did not listen on port {port} within {timeout_s:.0f}s"
    )


@task(
    container_image=SCENARIO_IMAGE,
    requests=Resources(cpu="8", mem="24Gi", gpu="1"),
    limits=Resources(cpu="8", mem="32Gi", gpu="1"),
    pod_template=_shared_volume_pod_template(gpu=True),
    retries=2,
    environment={
        "AUTO_E2E_TASK_IMAGE": SCENARIO_IMAGE,
        # CARLA renders off-screen; the driver needs every capability for Vulkan.
        "NVIDIA_DRIVER_CAPABILITIES": "all",
    },
)
def run_task(name: str, task_index: int, checkpoint_path: str, submission: int) -> int:
    """Run one task's cases against a policy of its own.

    Returns its index: a ``map_task`` tolerates a failed task only when the task has
    an output. A case that runs and fails its scenario is a result, not a failed
    task; this fails only when the task itself could not run.
    """
    batch_dir = _batch_dir(name)
    policy = subprocess.Popen(_policy_command(checkpoint_path, POLICY_PORT))
    try:
        _wait_for_port(policy, POLICY_PORT, POLICY_READY_TIMEOUT_S)
        _run([
            "scenario-flyte", "run-task", batch_dir, str(task_index),
            "--submission", str(submission),
        ])
    finally:
        policy.send_signal(signal.SIGINT)
        try:
            policy.wait(timeout=POLICY_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            policy.kill()
            policy.wait()
    return task_index


@task(
    container_image=SCENARIO_IMAGE,
    requests=Resources(cpu="2", mem="4Gi"),
    limits=Resources(cpu="2", mem="8Gi"),
    pod_template=_shared_volume_pod_template(gpu=False),
    environment={"AUTO_E2E_TASK_IMAGE": SCENARIO_IMAGE, "MLFLOW_TRACKING_URI": MLFLOW_URI},
)
def collect(name: str, checkpoint_path: str, experiment: str) -> bool:
    """Whether every case passed, and record the batch in MLflow.

    A batch whose scenarios fail is a result, not a failed workflow; this fails only
    when the batch cannot be collected at all.
    """
    batch_dir = _batch_dir(name)
    done = subprocess.run(["scenario-flyte", "collect", batch_dir], check=False)
    results_path = f"{batch_dir}/batch_results.json"
    if not os.path.exists(results_path):
        raise RuntimeError(
            f"{batch_dir} could not be collected: {results_path} was not written"
        )
    with open(results_path, "r", encoding="utf-8") as handle:
        results = json.load(handle)
    _record(name, checkpoint_path, experiment, batch_dir, results)
    return done.returncode == 0


def config_digest(manifest: Any) -> str:
    """One digest over what every case of a batch was prepared to run.

    ACS already records it per case: a manifest case holds its resolved config and
    the sha256 of every file that config names (``slurm/manifest.py``
    ``config_files``), and the worker refuses a case that no longer resolves to the
    config it was prepared with. This is that record reduced to one value, so that
    two batches can be told apart, or recognised, by a search rather than by reading
    two manifests.
    """
    cases = manifest.get("cases", []) if isinstance(manifest, dict) else []
    canonical = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def map_records(batch_dir: str) -> List[dict]:
    """The ``map`` record of every trajectory log a batch's runs wrote.

    ACS writes one at the head of each log (schema 2): the map's ``name``, the
    ``source`` it resolved to and the ``sha256`` of the Lanelet2 and OpenDRIVE files
    the run read.
    """
    records = []
    for path in sorted(Path(batch_dir).rglob(f"*{TRAJECTORY_SUFFIX}")):
        record = _map_record(path)
        if record is not None:
            records.append(record)
    return records


def _map_record(path: Path) -> dict | None:
    """The ``map`` line of one trajectory log, without reading the whole log."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for _, line in zip(range(_MAP_RECORD_SEARCH_LINES), handle):
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("type") == "map":
                    return record
    except OSError:
        return None
    return None


def map_params(records: Iterable[dict]) -> dict[str, str]:
    """What map the batch ran on, as parameters, and whether it ran on one.

    The map a closed-loop result is about is the one the runs read, not the one the
    config named: ``map.pack`` may name a branch, and a branch is resolved again by
    every task of a batch (ACS ``docs/maps.md``, *Pinning and why it matters*), so a
    batch can mix revisions without saying so. These come from the runs themselves,
    and ``map.revisions`` is how many distinct ones they found -- anything but 1 is
    worth looking at.
    """
    found: dict[str, set] = {"name": set(), "source": set(), "lanelet2": set(), "opendrive": set()}
    for record in records:
        found["name"].add(str(record.get("name") or ""))
        found["source"].add(str(record.get("source") or ""))
        for key in ("lanelet2", "opendrive"):
            file_record = record.get(key)
            digest = file_record.get("sha256") if isinstance(file_record, dict) else None
            found[key].add(str(digest or ""))
    revisions = {
        (record.get("name"), record.get("source"),
         (record.get("lanelet2") or {}).get("sha256") if isinstance(record.get("lanelet2"), dict)
         else None)
        for record in records
    }
    params = {"map.revisions": str(len(revisions))}
    for key, values in found.items():
        stated = sorted(value for value in values if value)
        if stated:
            params[f"map.{key}" if key in {"name", "source"} else f"map.{key}_sha256"] = (
                _joined(stated)
            )
    return params


def _joined(values: List[str]) -> str:
    """The values as one parameter, short enough for MLflow to take."""
    joined = " | ".join(values)
    if len(joined) <= _PARAM_VALUE_LIMIT:
        return joined
    return joined[: _PARAM_VALUE_LIMIT - 3] + "..."


def _record(
    name: str, checkpoint_path: str, experiment: str, batch_dir: str, results: Any
) -> None:
    """Log the batch's outcome, what it was prepared to run, and what ran it.

    A closed-loop result is comparable only against a run of the same scenarios on
    the same software and the same roads, so all three go in: the digest of the
    batch's prepared cases, the map its runs actually read, and the versions of
    everything between the model and the road.
    """
    import mlflow

    manifest_path = f"{batch_dir}/slurm/manifest.json"
    manifest: Any = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)

    cases = results.get("cases", results if isinstance(results, list) else [])
    passed = sum(1 for case in cases if str(case.get("result", "")).upper() == "PASS")
    maps = map_records(batch_dir)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"carla-{name}"):
        mlflow.log_params({
            "batch": name,
            "batch_dir": batch_dir,
            "checkpoint_path": checkpoint_path,
            "task_image": SCENARIO_IMAGE,
            "scenario_config_sha256": config_digest(manifest),
            **map_params(maps),
            **{f"version.{package}": found for package, found in _versions().items()},
        })
        mlflow.log_metrics({
            "cases": len(cases),
            "passed": passed,
            # A batch that mixed map revisions is not one result; 1 is the only
            # number that needs no explanation.
            "map_revisions": len({
                (record.get("name"), record.get("source")) for record in maps
            }),
        })
        mlflow.log_artifact(f"{batch_dir}/batch_results.json")
        if os.path.exists(manifest_path):
            # The digest's source: every case's resolved config and file hashes.
            mlflow.log_artifact(manifest_path)
        if os.path.exists(LOCKED_REQUIREMENTS):
            # What the image was built from, as the image itself records it.
            mlflow.log_artifact(LOCKED_REQUIREMENTS)


def _versions() -> dict[str, str]:
    """The installed versions a closed-loop result depends on.

    What is installed, not what was asked for: the image is built from
    ``experiment/closed-loop-carla/uv.lock``, and this is what that resolved to.
    """
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in (
        "autoware-carla-scenario",
        "autoe2e-acs",
        "carla-driver-interface",
        "simple-lanelet2",
    ):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "absent"
    carla = os.environ.get("CARLA_VERSION")
    if carla:
        found["carla"] = carla
    return found


@dynamic(
    container_image=SCENARIO_IMAGE,
    requests=Resources(cpu="1", mem="2Gi"),
    limits=Resources(cpu="1", mem="4Gi"),
    pod_template=_shared_volume_pod_template(gpu=False),
    environment={"AUTO_E2E_TASK_IMAGE": SCENARIO_IMAGE},
)
def run_tasks(
    name: str,
    tasks: List[int],
    submission: int,
    checkpoint_path: str,
    concurrency: int,
) -> List[int]:
    """Fan the submission's tasks out, as many at once as ``concurrency`` allows.

    Dynamic because how many tasks there are is the batch's answer, not the
    workflow's: ``prepare`` decides it from the sweep and ``launcher.cases_per_task``.
    """
    runner = map_task(
        functools.partial(
            run_task,
            name=name,
            checkpoint_path=checkpoint_path,
            submission=submission,
        ),
        concurrency=concurrency,
        # Let the batch be collected when some tasks were lost: their cases come out
        # as ERROR and `scenario-flyte resubmit` runs them again. At least one task
        # must succeed.
        min_success_ratio=0.01,
    )
    return runner(task_index=tasks)


@workflow
def carla_scenario_batch(
    name: str,
    overrides: List[str],
    checkpoint_path: str,
    experiment: str = "closed-loop-carla",
    concurrency: int = 16,
) -> bool:
    """One closed-loop batch in CARLA, one pod per chunk of cases.

    Returns whether every case passed, so a batch whose scenarios fail is a result
    rather than a failed workflow::

        pyflyte run --remote Platform/pipelines/carla_scenario.py carla_scenario_batch \\
            --name run-1 --checkpoint_path /mnt/acs/checkpoints/epoch5.pt \\
            --overrides '["scenario=cut_in/*", "map=town10hd_opt", "driver=autoe2e_nuplan"]'
    """
    plan = prepare(name=name, overrides=overrides)
    done = run_tasks(
        name=name,
        tasks=plan.tasks,
        submission=plan.submission,
        checkpoint_path=checkpoint_path,
        concurrency=concurrency,
    )
    passed = collect(name=name, checkpoint_path=checkpoint_path, experiment=experiment)
    # `collect` takes no output of the fan-out, so say that it runs after it.
    done >> passed
    return passed
