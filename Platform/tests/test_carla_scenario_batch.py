"""Contract for closed-loop CARLA batches on Flyte: the workflow and what runs it.

A batch's cases run as the tasks of a ``map_task``, one pod per chunk, each with a
CARLA of its own and a GPU. Three things have to agree for that to work at all, and
none of them is checked by running the workflow: the tasks' pods ask for the node
pool that exists, the pool and the Kueue flavor name the same label and taint, and
every pod mounts the batch's volume at the path the batch's manifest records.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("flytekit")

from Platform.pipelines import carla_scenario as batch  # noqa: E402

K8S = Path(__file__).resolve().parents[1] / "k8s"
NODEPOOL = K8S / "karpenter-nodepools" / "carla-scenario-nodepool.yaml"
KUEUE = K8S / "kueue-config" / "kueue-objects.yaml"
VOLUME = K8S / "carla-scenario-volume.yaml"


def _documents(path: Path) -> list[dict]:
    return [document for document in yaml.safe_load_all(path.read_text()) if document]


def _by_kind(path: Path, kind: str) -> dict[str, dict]:
    return {
        document["metadata"]["name"]: document
        for document in _documents(path)
        if document["kind"] == kind
    }


def _requirement(pool: dict, key: str) -> list[str]:
    requirement, = [
        item
        for item in pool["spec"]["template"]["spec"]["requirements"]
        if item["key"] == key
    ]
    assert requirement["operator"] == "In"
    return requirement["values"]


# -- the node pool ----------------------------------------------------------


def test_the_pool_is_amd64_only() -> None:
    """CARLA ships for x86_64 alone."""
    pool = _by_kind(NODEPOOL, "NodePool")["carla-scenario"]
    assert _requirement(pool, "kubernetes.io/arch") == ["amd64"]


def test_the_pool_carries_the_label_and_taint_the_tasks_ask_for() -> None:
    pool = _by_kind(NODEPOOL, "NodePool")["carla-scenario"]
    template = pool["spec"]["template"]
    assert template["metadata"]["labels"] == {"workload-type": batch.WORKLOAD_TYPE}
    assert _requirement(pool, "workload-type") == [batch.WORKLOAD_TYPE]
    assert template["spec"]["taints"] == [
        {"key": "nvidia.com/gpu", "effect": "NoSchedule"}
    ]


def test_the_pool_is_on_demand_only() -> None:
    """A spot reclaim loses the cases the task was running; a case cannot resume."""
    pool = _by_kind(NODEPOOL, "NodePool")["carla-scenario"]
    assert _requirement(pool, "karpenter.sh/capacity-type") == ["on-demand"]


def test_every_instance_type_is_a_gpu_one_with_room_for_both_processes() -> None:
    pool = _by_kind(NODEPOOL, "NodePool")["carla-scenario"]
    types = _requirement(pool, "node.kubernetes.io/instance-type")
    assert types, "the pool must name its instance types"
    for instance in types:
        family, size = instance.split(".")
        assert family.startswith(("g5", "g6", "gr6")), instance
        assert size != "xlarge", f"{instance} has only 4 vCPU for CARLA and the policy"


def test_the_pool_grants_a_gpu_per_node_it_may_create() -> None:
    pool = _by_kind(NODEPOOL, "NodePool")["carla-scenario"]
    limits = pool["spec"]["limits"]
    assert int(limits["nvidia.com/gpu"]) >= int(limits["nodes"])


# -- Kueue ------------------------------------------------------------------


def test_the_flavor_matches_the_pools_label_and_taint() -> None:
    flavor = _by_kind(KUEUE, "ResourceFlavor")["carla-scenario-flavor"]
    assert flavor["spec"]["nodeLabels"] == {"workload-type": batch.WORKLOAD_TYPE}
    assert flavor["spec"]["tolerations"] == [
        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    ]


def test_the_queue_covers_gpus_through_that_flavor() -> None:
    queue = _by_kind(KUEUE, "ClusterQueue")["carla-scenario-queue"]
    groups = {
        flavor["name"]: flavor["resources"]
        for group in queue["spec"]["resourceGroups"]
        for flavor in group["flavors"]
    }
    assert "carla-scenario-flavor" in groups
    gpus, = [
        item for item in groups["carla-scenario-flavor"] if item["name"] == "nvidia.com/gpu"
    ]
    assert int(gpus["nominalQuota"]) > 0


def test_a_local_queue_points_at_the_cluster_queue() -> None:
    local = _by_kind(KUEUE, "LocalQueue")
    assert "carla-scenario" in local
    assert local["carla-scenario"]["spec"]["clusterQueue"] == "carla-scenario-queue"


def test_the_pool_may_not_outgrow_the_queue() -> None:
    pool = _by_kind(NODEPOOL, "NodePool")["carla-scenario"]
    queue = _by_kind(KUEUE, "ClusterQueue")["carla-scenario-queue"]
    quota, = [
        item["nominalQuota"]
        for group in queue["spec"]["resourceGroups"]
        for flavor in group["flavors"]
        if flavor["name"] == "carla-scenario-flavor"
        for item in flavor["resources"]
        if item["name"] == "nvidia.com/gpu"
    ]
    assert int(pool["spec"]["limits"]["nvidia.com/gpu"]) <= int(quota)


# -- the batch's volume -----------------------------------------------------


def test_the_claim_is_shared_and_named_as_the_pods_mount_it() -> None:
    claim = _by_kind(VOLUME, "PersistentVolumeClaim")["acs-batches"]
    assert claim["spec"]["accessModes"] == ["ReadWriteMany"], (
        "every task of a batch writes into the batch directory at once"
    )
    assert claim["spec"]["storageClassName"] == "acs-efs-sc"


def test_the_storage_class_provisions_the_claim() -> None:
    storage_class = _by_kind(VOLUME, "StorageClass")["acs-efs-sc"]
    assert storage_class["provisioner"] == "efs.csi.aws.com"
    assert storage_class["reclaimPolicy"] == "Retain", "a batch's records outlive it"


# -- the tasks --------------------------------------------------------------


def _pod_spec(flyte_task):
    return flyte_task.pod_template.pod_spec


def _mount_paths(flyte_task) -> set[str]:
    container, = _pod_spec(flyte_task).containers
    return {mount.mount_path for mount in container.volume_mounts}


def _claims(flyte_task) -> set[str]:
    return {
        volume.persistent_volume_claim.claim_name
        for volume in _pod_spec(flyte_task).volumes
        if volume.persistent_volume_claim is not None
    }


@pytest.mark.parametrize("flyte_task", [batch.prepare, batch.run_task, batch.collect])
def test_every_task_mounts_the_batch_volume_at_one_path(flyte_task) -> None:
    """ACS records the batch's absolute path, so every pod must agree on it."""
    assert batch.BATCH_ROOT in _mount_paths(flyte_task)
    assert "acs-batches" in _claims(flyte_task)


def test_the_case_task_asks_for_a_gpu_on_the_pool() -> None:
    assert batch.run_task.resources.requests.gpu == "1"
    assert batch.run_task.resources.limits.gpu == "1"
    spec = _pod_spec(batch.run_task)
    assert spec.node_selector == {
        "workload-type": batch.WORKLOAD_TYPE,
        "kubernetes.io/arch": "amd64",
    }
    assert [(toleration.key, toleration.effect) for toleration in spec.tolerations] == [
        ("nvidia.com/gpu", "NoSchedule")
    ]


def test_the_case_task_gets_shared_memory_and_the_vulkan_capabilities() -> None:
    assert "/dev/shm" in _mount_paths(batch.run_task)
    assert batch.run_task.environment["NVIDIA_DRIVER_CAPABILITIES"] == "all"


@pytest.mark.parametrize("flyte_task", [batch.prepare, batch.collect])
def test_the_bookkeeping_tasks_need_no_gpu_and_no_pool(flyte_task) -> None:
    """They start no CARLA, so they run on any node, arm64 among them."""
    assert flyte_task.resources.requests.gpu is None
    assert flyte_task.resources.limits.gpu is None
    assert _pod_spec(flyte_task).node_selector == {}


def test_a_lost_case_task_is_tried_again() -> None:
    assert batch.run_task.metadata.retries == 2


# -- what the tasks run -----------------------------------------------------


def test_the_batch_directory_is_one_path_element() -> None:
    assert batch._batch_dir("run-1") == f"{batch.BATCH_ROOT}/run-1"
    for bad in ("../escape", "a/b", "", "-leading", "x" * 64):
        with pytest.raises(ValueError, match="batch name"):
            batch._batch_dir(bad)


def test_the_policy_is_served_as_the_plugin_documents_it() -> None:
    command = batch._policy_command("/mnt/acs/checkpoints/epoch5.pt", 50051)
    assert command[:2] == ["carla-driver-interface", "serve"]
    assert "acs_autoe2e.policy:AutoE2EPolicy" in command
    assert "checkpoint_path=/mnt/acs/checkpoints/epoch5.pt" in command
    assert command[-2:] == ["--port", "50051"]


@pytest.mark.parametrize("checkpoint", ["MOCK", "UNTRAINED", "/abs/path.pt"])
def test_the_stand_in_checkpoints_are_allowed(checkpoint: str) -> None:
    assert batch._policy_command(checkpoint, 1) is not None


@pytest.mark.parametrize(
    "checkpoint", ["relative.pt", "/abs/path.pt; rm -rf /", "/abs/path.txt", ""]
)
def test_a_checkpoint_that_is_not_one_is_refused(checkpoint: str) -> None:
    with pytest.raises(ValueError, match="checkpoint"):
        batch._policy_command(checkpoint, 1)


def test_the_policy_port_is_the_one_the_driver_preset_dials() -> None:
    assert batch.POLICY_PORT == 50051


# -- what a result is comparable against ------------------------------------


def test_the_image_installs_the_scenario_side_from_the_lock() -> None:
    """A lower bound would let two batches run different ACS versions."""
    dockerfile = (
        Path(__file__).resolve().parents[1] / "docker" / "carla-scenario" / "Dockerfile"
    ).read_text()
    assert "uv export --frozen" in dockerfile
    assert "experiment/closed-loop-carla" in dockerfile
    assert "autoware-carla-scenario>=" not in dockerfile, (
        "the scenario side comes from the lock, not from a specifier"
    )
    assert batch.LOCKED_REQUIREMENTS in dockerfile, (
        "the export stays in the image, and collect logs it"
    )


def test_the_lock_pins_the_scenario_side_exactly() -> None:
    lock = (
        Path(__file__).resolve().parents[2]
        / "experiment" / "closed-loop-carla" / "uv.lock"
    ).read_text()
    for package in ("autoware-carla-scenario", "carla-driver-interface"):
        assert f'name = "{package}"' in lock
    # uv.lock states one version per package; a specifier would not be a lock.
    assert "specifier" not in lock.split('name = "autoware-carla-scenario"')[1][:200]


def test_the_config_digest_is_the_manifests_prepared_cases() -> None:
    """ACS records each case's resolved config and its files' hashes; this is them."""
    manifest = {
        "version": 1,
        "cases": [
            {"index": 0, "label": "left", "config": {"a": 1},
             "files": {"/maps/town.osm": "ab" * 32}},
        ],
    }
    digest = batch.config_digest(manifest)
    assert len(digest) == 64 and digest == batch.config_digest(dict(manifest))
    # Anything the manifest records about a case changes it.
    changed = {"version": 1, "cases": [
        {"index": 0, "label": "left", "config": {"a": 2},
         "files": {"/maps/town.osm": "ab" * 32}},
    ]}
    assert batch.config_digest(changed) != digest
    rehashed = {"version": 1, "cases": [
        {"index": 0, "label": "left", "config": {"a": 1},
         "files": {"/maps/town.osm": "cd" * 32}},
    ]}
    assert batch.config_digest(rehashed) != digest
    # What the batch is, not how its manifest was written.
    assert batch.config_digest({"cases": manifest["cases"], "version": 2}) == digest


def test_a_manifest_that_is_not_one_still_digests() -> None:
    assert len(batch.config_digest({})) == 64
    assert batch.config_digest([]) == batch.config_digest({})


# -- which roads the result is about ----------------------------------------

MAP_RECORD = {
    "type": "map",
    "name": "Town10HD_Opt",
    "source": "carla-pack:tier4/carla-packs/NishishinjukuPack@1.2.0",
    "lanelet2": {"path": "/maps/lanelet2_map.osm", "sha256": "5d88" + "0" * 60, "bytes": 1},
    "opendrive": {"path": "/maps/Town10HD_Opt.xodr", "sha256": "9a1f" + "0" * 60, "bytes": 2},
}


def _batch_with_logs(root: Path, records: list[dict]) -> str:
    """A batch directory holding one trajectory log per record, as ACS writes them."""
    outputs = root / "outputs" / "2026-11-30" / "12-00-00"
    outputs.mkdir(parents=True)
    for index, record in enumerate(records):
        lines = [
            {"type": "world", "schema_version": 2, "map": "Carla/Maps/Town10HD_Opt"},
            record,
            {"type": "state", "t": 0.0},
        ]
        (outputs / f"case{index}.trajectory.jsonl").write_text(
            "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
        )
    return str(root)


def test_the_map_comes_from_what_the_runs_read(tmp_path: Path) -> None:
    """Not from the config: a `map.pack` may name a branch, resolved per task."""
    batch_dir = _batch_with_logs(tmp_path, [MAP_RECORD, MAP_RECORD])
    params = batch.map_params(batch.map_records(batch_dir))
    assert params["map.name"] == "Town10HD_Opt"
    assert params["map.source"] == "carla-pack:tier4/carla-packs/NishishinjukuPack@1.2.0"
    assert params["map.lanelet2_sha256"] == MAP_RECORD["lanelet2"]["sha256"]
    assert params["map.opendrive_sha256"] == MAP_RECORD["opendrive"]["sha256"]
    assert params["map.revisions"] == "1"


def test_a_batch_that_mixed_map_revisions_says_so(tmp_path: Path) -> None:
    moved = dict(MAP_RECORD, source="carla-pack:tier4/carla-packs/NishishinjukuPack@1.3.0")
    params = batch.map_params(batch.map_records(_batch_with_logs(tmp_path, [MAP_RECORD, moved])))
    assert params["map.revisions"] == "2"
    assert "1.2.0" in params["map.source"] and "1.3.0" in params["map.source"]


def test_a_batch_whose_cases_never_ran_has_no_map(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    params = batch.map_params(batch.map_records(str(tmp_path)))
    assert params == {"map.revisions": "0"}


def test_the_map_record_is_read_without_the_rest_of_the_log(tmp_path: Path) -> None:
    """A trajectory log is long; only its head is ever read."""
    batch_dir = _batch_with_logs(tmp_path, [MAP_RECORD])
    log, = (tmp_path / "outputs").rglob("*.trajectory.jsonl")
    with open(log, "a", encoding="utf-8") as handle:
        for index in range(10_000):
            handle.write(json.dumps({"type": "state", "t": index * 0.05}) + "\n")
    assert batch.map_params(batch.map_records(batch_dir))["map.name"] == "Town10HD_Opt"


def test_a_log_without_a_map_record_is_skipped(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    # Schema version 1 wrote no `map` record, and a truncated log may have none.
    (outputs / "old.trajectory.jsonl").write_text(
        json.dumps({"type": "world", "map": "Carla/Maps/Town10HD_Opt"}) + "\nnot json\n",
        encoding="utf-8",
    )
    assert batch.map_records(str(tmp_path)) == []


def test_a_long_value_is_cut_to_what_mlflow_takes(tmp_path: Path) -> None:
    many = [
        dict(MAP_RECORD, source=f"carla-pack:tier4/carla-packs/Pack@{index}.0.0")
        for index in range(100)
    ]
    params = batch.map_params(batch.map_records(_batch_with_logs(tmp_path, many)))
    assert len(params["map.source"]) <= 500
    assert params["map.revisions"] == "100"
