"""Bounded GPU inventory and source-lease process attribution; no admission writes.

The default device query is ``nvidia-smi``. ``ORA_GPU_QUERY=amd`` selects the
AMD query below, the one source every GPU check uses on ROCm hosts.
"""
from __future__ import annotations
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping
from .resources import ExecutionResourceError
from .resource_admission import _lease_key
# nvidia-smi slows with the number of CUDA processes on a node (about 13 s with
# ~100 MPS seed-scan workers on an H200 node); the bound only stops a wedged
# driver from hanging a claim.
GPU_MEMORY_PROBE_TIMEOUT_S = 60
GPU_QUERY_ENV = "ORA_GPU_QUERY"
# amd-smi lists every GPU on the host even inside a container that admits one,
# so the visible devices are named by PCI address; position is the CUDA/HIP
# ordinal, as CUDA_VISIBLE_DEVICES numbers them.
AMD_GPU_BDFS_ENV = "ORA_AMD_GPU_BDFS"
_MIB = 1024 * 1024
_AMD_SMI_UNIT = {"B": 1, "KB": 1024, "MB": _MIB, "GB": 1024 * _MIB}


def amd_gpu_query_selected(environ: Mapping[str, str] | None = None) -> bool:
    """Whether GPU checks read AMD devices; an unknown backend name refuses."""

    value = (os.environ if environ is None else environ).get(GPU_QUERY_ENV, "nvidia")
    if value not in ("nvidia", "amd"):
        raise ExecutionResourceError(f"{GPU_QUERY_ENV}={value!r}; expected nvidia or amd")
    return value == "amd"


def _amd_json(argv: list[str]) -> Any:
    tool = shutil.which(argv[0])
    if tool is None:
        raise ExecutionResourceError(f"{argv[0]} is unavailable")
    try:
        completed = subprocess.run(
            [tool, *argv[1:]], capture_output=True, text=True,
            timeout=GPU_MEMORY_PROBE_TIMEOUT_S, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExecutionResourceError(f"{argv[0]} did not answer ({type(exc).__name__})") from exc
    if completed.returncode:
        raise ExecutionResourceError(f"{argv[0]} exited {completed.returncode}")
    try:
        return json.loads(completed.stdout)
    except ValueError as exc:
        raise ExecutionResourceError(f"{argv[0]} returned malformed JSON") from exc


def amd_gpu_devices(environ: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """The visible AMD GPUs in ordinal order: index, uuid, free and total MiB.

    Any listed address that the tools cannot find, or whose memory reading is
    missing or implausible, refuses the whole query rather than dropping it.
    """

    raw = (os.environ if environ is None else environ).get(AMD_GPU_BDFS_ENV, "")
    bdfs = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not bdfs:
        raise ExecutionResourceError(f"{AMD_GPU_BDFS_ENV} is not set")
    listed = {
        str(entry["bdf"]).lower(): entry
        for entry in _amd_json(["amd-smi", "list", "--json"])
        if isinstance(entry, Mapping) and "bdf" in entry
    }
    cards = {
        str(card.get("PCI Bus", "")).lower(): card
        for card in _amd_json(["rocm-smi", "--showmeminfo", "vram", "--showbus", "--json"]).values()
        if isinstance(card, Mapping)
    }
    devices = []
    for index, bdf in enumerate(bdfs):
        if bdf not in listed or bdf not in cards:
            raise ExecutionResourceError(f"GPU {bdf} is not visible to amd-smi and rocm-smi")
        try:
            total = int(cards[bdf]["VRAM Total Memory (B)"])
            used = int(cards[bdf]["VRAM Total Used Memory (B)"])
            uuid, amd_gpu = f"GPU-{listed[bdf]['uuid']}", int(listed[bdf]["gpu"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ExecutionResourceError(f"GPU {bdf}: amd-smi or rocm-smi omitted a field") from exc
        # Judged in bytes and floored after subtracting, so rounding never admits a byte that is not free.
        if total < _MIB or not 0 <= used <= total:
            raise ExecutionResourceError(f"GPU {bdf}: implausible memory {used}/{total} bytes")
        devices.append({"index": str(index), "uuid": uuid, "bdf": bdf, "amd_gpu": amd_gpu,
                        "free_mib": (total - used) // _MIB, "total_mib": total // _MIB})
    return devices


def amd_compute_apps(devices: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    """(uuid, pid, used MiB) of compute processes on ``devices``; empty is valid.

    Inside a container amd-smi sees only its own PID namespace, so foreign use
    shows up solely as used memory, which admission already charges in full.
    """

    uuid_of = {device["amd_gpu"]: device["uuid"] for device in devices}
    apps = []
    for entry in _amd_json(["amd-smi", "process", "--json"]):
        if not isinstance(entry, Mapping) or entry.get("gpu") not in uuid_of:
            continue
        for item in entry.get("process_list", []):
            info = item.get("process_info") if isinstance(item, Mapping) else None
            if not isinstance(info, Mapping):
                continue
            try:
                vram = info["memory_usage"]["vram_mem"]
                apps.append((uuid_of[entry["gpu"]], int(info["pid"]),
                             int(vram["value"]) * _AMD_SMI_UNIT[vram["unit"]] // _MIB))
            except (KeyError, TypeError, ValueError) as exc:
                raise ExecutionResourceError("amd-smi process omitted a field") from exc
    return apps


def lease_owner_pids(lease_root: Path) -> dict[int, str]:
    """Map every recorded lease-owning pid to its lease key, without the lock.

    Read before the registry lock so the claim-time device probe can attribute
    GPU memory to our own leased process trees. It deliberately never deletes
    a stale record and never decides admission: pricing happens later under
    the lock against the authoritative active set, and an attributed key that
    is absent there is simply not credited.
    """

    owners: dict[int, str] = {}
    if not lease_root.is_dir():
        return owners
    for path in sorted(lease_root.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, Mapping):
            continue
        key = _lease_key(record)
        for name in ("supervisor_pid", "launcher_pid"):
            pid = record.get(name)
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1:
                owners.setdefault(pid, key)
    return owners


def _process_ancestry(pid: int, limit: int = 64) -> list[int]:
    """Return ``pid`` and its ancestors, nearest first, read from ``/proc``."""

    chain: list[int] = []
    current = pid
    while current > 1 and len(chain) < limit:
        chain.append(current)
        try:
            stat = Path(f"/proc/{current}/stat").read_text(encoding="utf-8")
        except (OSError, ValueError):
            break
        # The command name sits in parentheses and may itself contain spaces
        # and ')', so the parent pid is the second field after the last one.
        fields = stat.rpartition(")")[2].split()
        if len(fields) < 2 or not fields[1].isdigit():
            break
        parent = int(fields[1])
        if parent in chain:
            break
        current = parent
    return chain


def _nvidia_smi_rows(query: str) -> list[list[str]]:
    """Return one nvidia-smi CSV query as trimmed fields, or refuse."""

    nvidia = shutil.which("nvidia-smi")
    if nvidia is None:
        raise ExecutionResourceError("nvidia-smi is unavailable")
    try:
        completed = subprocess.run(
            [nvidia, query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
            timeout=GPU_MEMORY_PROBE_TIMEOUT_S, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        # Operator-visible refusals never echo driver output: a wedged
        # nvidia-smi writes unbounded text that would land in run evidence.
        raise ExecutionResourceError(
            f"nvidia-smi did not answer ({type(exc).__name__})"
        ) from exc
    if completed.returncode:
        raise ExecutionResourceError(
            f"nvidia-smi exited {completed.returncode}"
        )
    return [
        [item.strip() for item in line.split(",")]
        for line in completed.stdout.splitlines() if line.strip()
    ]


def _gpu_memory_inventory(
    owner_pids: Mapping[int, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return per-device memory and the part of it our own leases hold.

    ``free_mib`` and ``total_mib`` are read exactly as preflight reads them.
    ``leased_mib`` maps a lease key to the device memory currently held by
    compute processes descended from that lease's launcher or supervisor pid.

    Every other byte in use is deliberately left unattributed and is therefore
    charged in full against a claim: a foreign job, another user's process, a
    resident service that holds no lease, driver and display reserve, and any
    of our own workers whose process tree no longer reaches its lease. Failing
    to recognise our own usage costs capacity; failing to see foreign usage
    would cost a run, so the attribution only ever credits what it can prove.
    """

    owners = dict(owner_pids or {})
    devices: dict[str, dict[str, Any]] = {}
    index_of_uuid: dict[str, str] = {}
    amd = amd_gpu_devices() if amd_gpu_query_selected() else None
    gpu_rows = (
        [[d["index"], d["uuid"], str(d["free_mib"]), str(d["total_mib"])] for d in amd]
        if amd is not None
        else _nvidia_smi_rows("--query-gpu=index,uuid,memory.free,memory.total")
    )
    for fields in gpu_rows:
        if len(fields) != 4 or not all(
            fields[position].isdigit() for position in (0, 2, 3)
        ):
            continue
        devices[fields[0]] = {
            "free_mib": int(fields[2]),
            "total_mib": int(fields[3]),
            "leased_mib": {},
        }
        index_of_uuid[fields[1]] = fields[0]
    if not devices:
        raise ExecutionResourceError("nvidia-smi reported no GPU memory")
    app_rows = (
        [[uuid, str(pid), str(used)] for uuid, pid, used in amd_compute_apps(amd)]
        if amd is not None
        else _nvidia_smi_rows("--query-compute-apps=gpu_uuid,pid,used_memory")
    )
    for fields in app_rows:
        if len(fields) != 3 or not (fields[1].isdigit() and fields[2].isdigit()):
            continue
        device = index_of_uuid.get(fields[0])
        if device is None:
            continue
        key = next(
            (
                owners[ancestor]
                for ancestor in _process_ancestry(int(fields[1]))
                if ancestor in owners
            ),
            None,
        )
        if key is None:
            continue
        leased = devices[device]["leased_mib"]
        leased[key] = leased.get(key, 0) + int(fields[2])
    return devices
