"""ORA_GPU_QUERY=amd: every GPU check reads the same AMD devices, named by PCI address, and fails closed.

The fixtures in tests/data/amd_smi/ were captured on an eight-GPU MI325X node, with a 1 GiB PyTorch process
on GPU 6 (PCI 0000:b3:00.0) and other users' processes on every GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ora.app import run as ora_run
from ora.orchestrator.backends.libero_pro import preflight as libero_preflight
from ora.orchestrator.preflight import gates, resource_inventory
from ora.orchestrator.preflight.resources import ExecutionResourceError

DATA = Path(__file__).resolve().parents[3] / "data" / "amd_smi"
TARGET = "0000:b3:00.0"
TARGET_UUID = "GPU-0f0074b9-0000-1000-8033-a17fc1a3785c"
OURS, SHARED = 3495452, 3469151  # the 1 GiB process on GPU 6; a process that holds a context on GPUs 5 and 6


def recorded() -> dict:
    return {"amd-smi list": json.loads((DATA / "amd_smi_list.json").read_text()),
            "rocm-smi --showmeminfo": json.loads((DATA / "rocm_smi_meminfo.json").read_text()),
            "amd-smi process": json.loads((DATA / "amd_smi_process.json").read_text())}


@pytest.fixture
def amd(monkeypatch):
    outputs = recorded()

    def fake(argv):
        value = outputs[" ".join(argv[:2])]
        if isinstance(value, Exception):
            raise value
        return json.loads(json.dumps(value))

    monkeypatch.setenv("ORA_GPU_QUERY", "amd")
    monkeypatch.setenv("ORA_AMD_GPU_BDFS", TARGET)
    monkeypatch.setattr(resource_inventory, "_amd_json", fake)
    return outputs


def launch_gate(monkeypatch, minimum_mib: int) -> dict:
    binding = {"schema": gates.RESOURCE_BINDING_SCHEMA, "profile_id": "mesa",
               "worker_environment": {"CUDA_VISIBLE_DEVICES": "0"}, "minimum_free_memory_mib": minimum_mib}
    monkeypatch.setattr(gates, "resolve_execution_resource", lambda *a, **k: dict(binding))
    return gates._execution_resource({"runtime": {"kind": "libero_pro", "resource_binding": binding}})


def test_the_named_gpu_is_ordinal_zero_with_its_recorded_memory_and_processes(amd):
    devices = resource_inventory.amd_gpu_devices()
    # 274542362624 B total, 1900023808 B used: free is floored after subtracting bytes.
    assert [(d["index"], d["uuid"], d["free_mib"], d["total_mib"]) for d in devices] == [
        ("0", TARGET_UUID, 260011, 261824)]
    assert resource_inventory.amd_compute_apps(devices) == [(TARGET_UUID, SHARED, 1), (TARGET_UUID, OURS, 1142)]


def test_inventory_credits_only_this_gpus_leased_processes(amd, monkeypatch):
    monkeypatch.setattr(resource_inventory, "_process_ancestry", lambda pid: [pid, 77] if pid == OURS else [pid])
    inventory = resource_inventory._gpu_memory_inventory({77: "lease-a"})
    assert inventory == {"0": {"free_mib": 260011, "total_mib": 261824, "leased_mib": {"lease-a": 1142}}}


def test_every_entry_point_agrees_on_the_same_gpu(amd, monkeypatch):
    check = libero_preflight._gpu_check()
    assert check["passed"] is True and f"GPU 0: AMD GPU {TARGET} (UUID: {TARGET_UUID})" in check["detail"]
    ora_run.check_gpu(0)
    with pytest.raises(ValueError):
        ora_run.check_gpu(1)
    admitted = launch_gate(monkeypatch, 8192)
    assert admitted["passed"] is True and admitted["detail"]["free_memory_mib"] == 260011
    assert launch_gate(monkeypatch, 260012)["passed"] is False


IMPLAUSIBLE = {"card6": {"PCI Bus": TARGET.upper(), "VRAM Total Memory (B)": "274542362624",
                         "VRAM Total Used Memory (B)": "274542362625"}}


@pytest.mark.parametrize("environ, outputs, reason", [
    ({"ORA_AMD_GPU_BDFS": ""}, {}, "ORA_AMD_GPU_BDFS is not set"),
    ({"ORA_AMD_GPU_BDFS": "0000:ee:00.0"}, {}, "not visible"),
    ({}, {"amd-smi list": ExecutionResourceError("amd-smi exited 1")}, "amd-smi exited 1"),
    ({}, {"amd-smi list": ExecutionResourceError("amd-smi is unavailable")}, "amd-smi is unavailable"),
    ({}, {"rocm-smi --showmeminfo": IMPLAUSIBLE}, "implausible memory"),
    ({"ORA_GPU_QUERY": "intel"}, {}, "expected nvidia or amd"),
])
def test_every_entry_point_refuses_the_same_failures(amd, monkeypatch, environ, outputs, reason):
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    amd.update(outputs)
    with pytest.raises(ExecutionResourceError, match=reason):
        resource_inventory._gpu_memory_inventory({})
    check = libero_preflight._gpu_check()
    assert check["passed"] is False and reason in check["detail"]
    with pytest.raises(RuntimeError, match=reason):
        ora_run.check_gpu(0)
    refused = launch_gate(monkeypatch, 8192)
    assert refused["passed"] is False and reason in refused["detail"]["error"]


def test_process_query_failure_refuses_but_no_processes_is_valid(amd):
    amd["amd-smi process"] = [{"gpu": 6, "process_list": [{"process_info": "No running processes detected"}]}]
    assert resource_inventory._gpu_memory_inventory({})["0"]["leased_mib"] == {}
    amd["amd-smi process"] = ExecutionResourceError("amd-smi did not answer (TimeoutExpired)")
    with pytest.raises(ExecutionResourceError, match="did not answer"):
        resource_inventory._gpu_memory_inventory({})


def test_a_missing_tool_refuses(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ExecutionResourceError) as failed:
        resource_inventory._amd_json(["amd-smi", "list", "--json"])
    assert str(failed.value) == "amd-smi is unavailable"


def test_a_failing_tool_refuses_without_echoing_its_output(monkeypatch, tmp_path):
    tool = tmp_path / "amd-smi"
    tool.write_text("#!/bin/sh\necho 'driver spew' >&2\nexit 7\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ExecutionResourceError) as failed:
        resource_inventory._amd_json(["amd-smi", "list", "--json"])
    assert str(failed.value) == "amd-smi exited 7"


def test_default_backend_is_unchanged(monkeypatch):
    monkeypatch.delenv("ORA_GPU_QUERY", raising=False)
    assert resource_inventory.amd_gpu_query_selected() is False
    seen = []
    monkeypatch.setattr(resource_inventory, "_nvidia_smi_rows", lambda query: seen.append(query) or (
        [["0", "GPU-n", "1000", "2000"]] if query.startswith("--query-gpu") else []))
    assert resource_inventory._gpu_memory_inventory({})["0"]["free_mib"] == 1000
    assert seen == ["--query-gpu=index,uuid,memory.free,memory.total",
                    "--query-compute-apps=gpu_uuid,pid,used_memory"]
