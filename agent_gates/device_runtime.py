"""Shared host-local Ascend NPU device window, quarantine, and runtime health monitor.

This module extracts the project-agnostic device lease window, per-card
reuse-safe quarantine marker, bounded ``npu-smi`` probes, and token-scoped
runtime health supervision shared across NPU adapters.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import tempfile
import threading
import time
from typing import Callable

from . import adapter_runtime, locking

HEALTH_TOKEN_ENV = "AGENT_GATES_RUN_HEALTH_TOKEN"
HEALTH_POLL_SECONDS = 0.5
HEALTH_PROBE_INTERVAL_SECONDS = 2.0
HEALTH_PROBE_TIMEOUT_SECONDS = 5.0
HEALTH_PROBE_FAILURE_LIMIT = 3
HEALTH_FATAL_CONFIRMATIONS = 2
HEALTH_EXTERNAL_CONFIRMATIONS = 2
HEALTH_MISSING_CONFIRMATIONS = 2
HEALTH_PID_RESCAN_SECONDS = 1.0
HEALTH_CLEANUP_GRACE_SECONDS = 2.0
HEALTH_CLEANUP_SECONDS = 10.0
HEALTH_WORKER_JOIN_SECONDS = 8.0
HEALTH_DEADLINE_SWEEP_GRACE_SECONDS = 0.25
HEALTH_DEADLINE_EXIT_SECONDS = 5.0

QUARANTINE_SUFFIX = ".quarantine.json"
QUARANTINE_SCHEMA = "agent-gates-device-quarantine/v1"

OCCUPANCY_POLICIES = frozenset({"exclusive", "shared_quiet"})
SHARED_MAX_EXT_PROCS_DEFAULT = 6
SHARED_MAX_HBM_MB_DEFAULT = 16384

_PROC_MEM_LINE = re.compile(
    r"Process id\s*:\s*(\d+)\s+Process name\s*:\s*(.*?)\s+Process memory\(MB\)\s*:\s*(\d+)"
)
_PROC_MEM_NPU = re.compile(r"^\s*NPU ID\s*:\s*(\d+)\s*$", re.MULTILINE)
_HEALTH_STATUS = re.compile(
    r"Health(?:\s+Status)?\s*:\s*([A-Za-z][A-Za-z _-]*)", re.IGNORECASE
)


_WCHAN_MARKERS = ("devdrv", "ascend", "npu", "hisi", "drv")


def wchan_supports_driver_wait(wchan: object) -> bool:
    text = str(wchan or "").strip().lower()
    return bool(text) and any(marker in text for marker in _WCHAN_MARKERS)


class DeviceRuntimeError(RuntimeError):
    """Raised when a device window, health probe, or cleanup refuses a run."""

    EXIT = adapter_runtime.BLOCKED_ENV

    def __init__(
        self,
        message: str,
        *,
        category: str = "environment",
        occupancy: str | None = None,
        completed=None,
        completed_returncode: int | None = None,
        failover_cause: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.occupancy = occupancy
        self.completed = completed
        self.completed_returncode = (
            completed_returncode
            if completed_returncode is not None
            else getattr(completed, "returncode", None)
        )
        self.failover_cause = failover_cause


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def window_evidence(occupancy: str, window: dict) -> dict:
    return {
        "windowOpened": True,
        "windowReleased": True,
        "occupancyRecorded": occupancy in {"free", "unknown"} or occupancy.startswith("shared("),
        "deviceWindow": window,
    }


def device_occupancy(
    device: str,
    *,
    exclusive: bool = False,
    error_cls: type[Exception] = DeviceRuntimeError,
) -> str:
    try:
        processes, _ = adapter_runtime.processes_on(int(device))
    except adapter_runtime.BlockedEnv as exc:
        if exclusive:
            raise error_cls(str(exc), category="infra", occupancy="unknown") from exc
        return "unknown"
    return "free" if not processes else f"shared({len(processes)})"


def device_occupancy_details(
    device: str,
    *,
    exclusive: bool = False,
    error_cls: type[Exception] = DeviceRuntimeError,
) -> tuple[str, list[dict[str, str]], int]:
    try:
        processes, _ = adapter_runtime.processes_on(int(device))
    except adapter_runtime.BlockedEnv as exc:
        if exclusive:
            raise error_cls(str(exc), category="occupancy", occupancy="unknown") from exc
        return "unknown", [], 0
    occ = "free" if not processes else f"shared({len(processes)})"
    total_mem_mb = 0
    for row in processes:
        try:
            total_mem_mb += int(row.get("memoryMb") or 0)
        except (TypeError, ValueError):
            pass
    return occ, processes, total_mem_mb


def quarantine_path(lease_path: str | Path, *, suffix: str = QUARANTINE_SUFFIX) -> Path:
    return Path(f"{lease_path}{suffix}")


def read_proc_stat(pid: int) -> dict | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        fields = raw.rsplit(")", 1)[1].split()
        return {
            "state": fields[0],
            "startTime": int(fields[19]),
        }
    except (IndexError, ValueError):
        return None


def read_proc_wchan(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/wchan").read_text(encoding="utf-8", errors="replace").strip() or None
    except OSError:
        return None


def read_proc_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def process_identity(pid: int) -> dict | None:
    """Snapshot a process identity that stays meaningful across pid reuse."""
    stat = read_proc_stat(pid)
    if stat is None or stat["state"] == "Z":
        return None
    return {
        "pid": int(pid),
        "startTime": int(stat["startTime"]),
        "state": stat["state"],
        "comm": read_proc_comm(pid),
    }


def identity_status(identity: object) -> str:
    """Return alive/gone/unknown for a recorded process identity."""
    if not isinstance(identity, dict):
        return "unknown"
    pid = identity.get("pid")
    started = identity.get("startTime")
    if type(pid) is not int or type(started) is not int or pid <= 0 or started <= 0:
        return "unknown"
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return "gone"
    except OSError:
        return "unknown"
    try:
        fields = raw.rsplit(")", 1)[1].split()
        state, start_time = fields[0], int(fields[19])
    except (IndexError, ValueError):
        return "unknown"
    if state == "Z":
        return "gone"
    if start_time != started:
        # The pid now belongs to an unrelated process; the recorded one exited.
        return "gone"
    return "alive"


def read_quarantine(
    lease_path: str | Path,
    *,
    suffix: str = QUARANTINE_SUFFIX,
    schema: str = QUARANTINE_SCHEMA,
) -> dict | None:
    """Check the per-card quarantine marker and clear it once every identity is gone."""
    path = quarantine_path(lease_path, suffix=suffix)
    try:
        raw = path.read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError as exc:
        return {
            "path": str(path),
            "blocked": True,
            "reason": f"quarantine marker is unreadable: {exc}",
            "processes": [],
            "alive": [],
            "unknown": [],
        }
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        return {
            "path": str(path),
            "blocked": True,
            "reason": f"quarantine marker is not valid JSON: {exc}",
            "processes": [],
            "alive": [],
            "unknown": [],
        }
    if not isinstance(payload, dict) or payload.get("schema") != schema:
        return {
            "path": str(path),
            "blocked": True,
            "reason": "quarantine marker has an unexpected schema",
            "processes": [],
            "alive": [],
            "unknown": [],
        }
    processes = payload.get("processes")
    if not isinstance(processes, list) or not processes:
        # Without a process identity no successor can confirm that the residue
        # exited, so this stays blocked rather than guessing.
        return {
            "path": str(path),
            "blocked": True,
            "reason": "quarantine marker records no process identity",
            "payload": payload,
            "processes": [],
            "alive": [],
            "unknown": [],
        }
    alive: list[dict] = []
    unknown: list[dict] = []
    for item in processes:
        status = identity_status(item)
        if status == "alive":
            alive.append(item)
        elif status == "unknown":
            unknown.append(item)
    if alive or unknown:
        return {
            "path": str(path),
            "blocked": True,
            "reason": payload.get("reason") or "an earlier run left device processes",
            "payload": payload,
            "processes": processes,
            "alive": alive,
            "unknown": unknown,
        }
    removed = True
    try:
        path.unlink()
    except (FileNotFoundError, ProcessLookupError):
        pass
    except OSError as exc:
        removed = False
        return {
            "path": str(path),
            "blocked": True,
            "reason": f"quarantine marker became unreadable while clearing: {exc}",
            "payload": payload,
            "processes": processes,
            "alive": [],
            "unknown": [],
            "removed": removed,
        }
    return {
        "path": str(path),
        "blocked": False,
        "cleared": True,
        "removed": removed,
        "payload": payload,
        "processes": processes,
        "alive": [],
        "unknown": [],
    }


def quarantine_cleanup(
    cleanup: dict,
    *,
    lease_path: str | None,
    resource: str,
    device: str,
    token: str,
    phase: str | None,
    reason: str,
    suffix: str = QUARANTINE_SUFFIX,
    schema: str = QUARANTINE_SCHEMA,
    process_identity_fn: Callable[[int], dict | None] | None = None,
) -> dict:
    """Persist surviving device work before the lease is released.

    A successor must not reuse the same physical card while these identities
    are still alive or cannot be inspected. The marker is per-card because the
    lease path is per-card.
    """
    if not lease_path:
        return {"written": False, "skipped": "no device lease path in this run"}
    id_fn = process_identity_fn or process_identity
    candidates: list[dict] = [
        item for item in (cleanup.get("survivingProcesses") or [])
        if isinstance(item, dict)
    ]
    known_pids = {item.get("pid") for item in candidates}
    for pid in cleanup.get("surviving") or []:
        if not isinstance(pid, int) or pid in known_pids:
            continue
        identity = id_fn(pid)
        if identity is not None:
            candidates.append(identity)
    identities: list[dict] = []
    for item in candidates:
        status = identity_status(item)
        if status in {"alive", "unknown"}:
            entry = dict(item)
            entry["status"] = status
            identities.append(entry)
    path = quarantine_path(lease_path, suffix=suffix)
    if not identities:
        cleanup["surviving"] = []
        return {"path": str(path), "written": False, "cleared": True, "processes": []}
    payload = {
        "schema": schema,
        "resource": resource,
        "device": device,
        "leasePath": str(lease_path),
        "token": token,
        "phase": phase,
        "reason": reason,
        "recordedAt": utc_timestamp(),
        "processes": identities,
        "cleanup": {
            "pids": cleanup.get("pids"),
            "sigterm": cleanup.get("sigterm"),
            "sigkill": cleanup.get("sigkill"),
            "seconds": cleanup.get("seconds"),
        },
    }
    record = {
        "path": str(path),
        "written": False,
        "schema": schema,
        "reason": reason,
        "phase": phase,
        "processes": identities,
    }
    shared = locking.is_shared_device_lock_root(path.parent)
    tmp_path: str | None = None
    try:
        locking.ensure_lock_dir(path.parent, shared=shared)
        fd, tmp_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o666 if shared else 0o600)
        os.replace(tmp_path, path)
        tmp_path = None
        record["written"] = True
    except OSError as exc:
        record["writeError"] = f"{type(exc).__name__}: {exc}"
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return record


def quarantine_block_message(lease_resource: str, quarantine: dict) -> str:
    unresolved = [
        f"pid={item.get('pid')}({item.get('comm') or '?'},{item.get('status', 'unknown')})"
        for item in (quarantine.get("alive") or []) + (quarantine.get("unknown") or [])
    ]
    raw_payload = quarantine.get("payload")
    payload: dict = raw_payload if isinstance(raw_payload, dict) else {}
    detail = f"reason={quarantine.get('reason')}"
    if payload.get("phase"):
        detail += f", phase={payload.get('phase')}"
    if payload.get("recordedAt"):
        detail += f", recordedAt={payload.get('recordedAt')}"
    if unresolved:
        detail += f", unresolved={', '.join(unresolved[:8])}"
    return (
        f"device lease {lease_resource} is quarantined by an earlier run "
        f"({detail}); marker {quarantine.get('path')}"
    )


@contextmanager
def open_device_window(
    device: str,
    *,
    warmup_seconds: float | None = None,
    wait_seconds: float | None = None,
    require_idle: bool = False,
    occupancy_policy: str = "exclusive",
    max_ext_procs: int = SHARED_MAX_EXT_PROCS_DEFAULT,
    max_hbm_mb: int = SHARED_MAX_HBM_MB_DEFAULT,
    enforce_proc_count: bool = True,
    exclusive: bool = False,
    exclusive_env_name: str = "AGENT_GATES_REQUIRE_EXCLUSIVE_DEVICE",
    occupancy_fn: Callable[[str], str] | None = None,
    occupancy_details_fn: Callable[[str], tuple[str, list[dict[str, str]], int]] | None = None,
    occupancy_snapshot_fn: Callable[[str, bool], tuple[str, list[dict[str, str]], int, int | None]] | None = None,
    raw_occupancy_fn: Callable[[str], str] | None = None,
    read_quarantine_fn: Callable[[str | Path], dict | None] | None = None,
    probe_config=None,
    probe_artifacts_dir: str | Path | None = None,
    remaining_deadline: float | None = None,
    device_model: str | None = None,
    error_cls: type[Exception] = DeviceRuntimeError,
    time_mod=None,
):
    clock = time_mod or time
    lease_path = os.environ.get("AGENT_GATES_DEVICE_LEASE_PATH", "").strip()
    lease_resource = os.environ.get("AGENT_GATES_DEVICE_LEASE_RESOURCE", f"npu:{device}").strip()
    if not lease_path:
        raise error_cls("AGENT_GATES_DEVICE_LEASE_PATH is required for windowed device runs")
    if wait_seconds is None:
        try:
            wait_seconds = float(os.environ.get("AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS", "60"))
        except ValueError as exc:
            raise error_cls("invalid AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS") from exc
    wait_seconds = max(0.0, float(wait_seconds))

    lease_file = Path(lease_path)
    shared = locking.is_shared_device_lock_root(lease_file.parent)
    fd = locking.open_lock_file(lease_file, shared=shared)
    started = clock.monotonic()
    deadline = started + wait_seconds
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    raise error_cls(
                        f"device lease {lease_resource} did not open within {wait_seconds}s",
                        category="occupancy",
                        occupancy="unknown",
                    ) from exc
                clock.sleep(min(0.05, remaining))

        q_reader = read_quarantine_fn or read_quarantine
        quarantine = q_reader(lease_path)
        if quarantine is not None and quarantine.get("blocked"):
            raise error_cls(
                quarantine_block_message(lease_resource, quarantine),
                category="occupancy",
                occupancy="quarantined",
            )

        opened = clock.monotonic()
        window_started = utc_timestamp()
        ext_procs: list[dict[str, str]] = []
        ext_mem_mb = 0
        npu_id: int | None = None
        if occupancy_policy == "shared_quiet":
            if occupancy_snapshot_fn is not None:
                occ, ext_procs, ext_mem_mb, npu_id = occupancy_snapshot_fn(device, False)
            elif occupancy_details_fn is not None:
                occ, ext_procs, ext_mem_mb = occupancy_details_fn(device)
            else:
                occ, ext_procs, ext_mem_mb = device_occupancy_details(
                    device, exclusive=exclusive, error_cls=error_cls
                )
        elif occupancy_snapshot_fn is not None and (
            occupancy_fn is None or occupancy_fn is raw_occupancy_fn
        ):
            occ, _, _, npu_id = occupancy_snapshot_fn(device, True)
        else:
            if occupancy_fn is not None:
                occ = occupancy_fn(device)
            else:
                occ = device_occupancy(device, exclusive=exclusive, error_cls=error_cls)
        probe_seconds = round(clock.monotonic() - opened, 3)
        if exclusive:
            if occ != "free":
                raise error_cls(
                    f"device {lease_resource} is {occ} and {exclusive_env_name} is set",
                    category="occupancy",
                    occupancy=occ,
                )
        elif occupancy_policy == "shared_quiet":
            if require_idle:
                if occ == "unknown":
                    raise error_cls(
                        f"device {lease_resource} occupancy is unknown under shared_quiet",
                        category="occupancy",
                        occupancy="unknown",
                    )
                if ext_mem_mb > max_hbm_mb or (enforce_proc_count and len(ext_procs) > max_ext_procs):
                    raise error_cls(
                        f"device {lease_resource} exceeds shared_quiet budget ({occ}, "
                        f"{ext_mem_mb}MB; limit {max_ext_procs} procs / {max_hbm_mb}MB)",
                        category="occupancy",
                        occupancy=occ,
                    )
        elif require_idle:
            if occ != "free":
                raise error_cls(
                    f"device {lease_resource} is {occ} and requires an idle device",
                    category="occupancy",
                    occupancy=occ,
                )

        active_probe_result: dict | None = None
        resolved_probe_cfg = probe_config
        if resolved_probe_cfg is None:
            cfg_path = os.environ.get("AGENT_GATES_ACTIVE_PROBE_CONFIG_PATH", "").strip()
            if cfg_path:
                from .config import ProbeConfig

                resolved_probe_cfg = ProbeConfig.from_json_file(Path(cfg_path))
        if resolved_probe_cfg is not None and getattr(resolved_probe_cfg, "enabled", False):
            from . import device_probe

            art_dir = probe_artifacts_dir or (
                os.environ.get("AGENT_GATES_ACTIVE_PROBE_ARTIFACT_DIR", "").strip() or None
            )
            rem = remaining_deadline
            if rem is None:
                dl_raw = os.environ.get("AGENT_GATES_DEADLINE_EPOCH", "").strip()
                if dl_raw:
                    try:
                        rem = max(0.0, float(dl_raw) - time.time())
                    except ValueError:
                        rem = None
            active_probe_result = device_probe.run_active_probe(
                device,
                probe_config=resolved_probe_cfg,
                lease_info={
                    "resource": lease_resource,
                    "path": lease_path,
                    "fd": fd,
                    "reusedForGate": True,
                    "heldAcrossGate": True,
                },
                remaining_deadline=rem,
                artifacts_dir=art_dir,
                device_model=device_model,
            )
            if active_probe_result.get("status") != "PASS":
                cleanup_info = active_probe_result.get("cleanup") or {}
                q_written = bool(cleanup_info.get("quarantineWritten"))
                cause = active_probe_result.get("failureClassification") or "device_unavailable"
                err = error_cls(
                    active_probe_result.get("error") or f"active device probe failed ({cause})",
                    category="infra",
                    occupancy="quarantined" if q_written else occ,
                    failover_cause=cause,
                )
                err.active_probe_result = active_probe_result
                raise err

        work_started = clock.monotonic()

        def finalize_window() -> tuple[str, dict]:
            win = {
                "resource": lease_resource,
                "path": lease_path,
                "startedAt": window_started,
                "releasedAt": utc_timestamp(),
                "waited": round(opened - started, 3),
                "heldSeconds": round(clock.monotonic() - work_started, 3),
                "probeSeconds": probe_seconds,
                "occupancy": occ,
            }
            if npu_id is not None:
                win["npuId"] = npu_id
            if warmup_seconds is not None:
                win["warmupSeconds"] = round(float(warmup_seconds), 3)
            if active_probe_result is not None:
                win["activeProbeSeconds"] = active_probe_result.get("elapsedSeconds")
                win["activeDeviceProbe"] = active_probe_result
            if occupancy_policy != "exclusive":
                win["occupancyPolicy"] = occupancy_policy
                win["externalProcessCount"] = len(ext_procs)
                win["externalMemoryMb"] = ext_mem_mb
            elif require_idle:
                win["requiredIdle"] = True
            if quarantine is not None:
                win["quarantine"] = {
                    "path": quarantine.get("path"),
                    "cleared": bool(quarantine.get("cleared")),
                    "removed": quarantine.get("removed"),
                    "reason": quarantine.get("reason"),
                    "processes": quarantine.get("processes") or [],
                }
            return occ, win

        yield finalize_window
    finally:
        os.close(fd)


def bounded_host_command(argv: list[str], timeout: float, *, time_mod=None) -> dict:
    """Run a small probe command with a hard wall-clock bound.

    The caller gets ``unreaped`` and ``wchan`` when even SIGKILL cannot make the
    probe exit (typically D-state in the driver). The probe process is put in its
    own session and is never allowed to become an unbounded wait.
    """
    clock = time_mod or time
    started = clock.monotonic()
    popen_kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "start_new_session": True,
    }
    if len(argv) >= 2 and argv[1:] == ["info"] and "ASCEND_RT_VISIBLE_DEVICES" in os.environ:
        popen_kwargs["env"] = {
            k: v for k, v in os.environ.items() if k != "ASCEND_RT_VISIBLE_DEVICES"
        }
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except (OSError, ValueError) as exc:
        return {
            "argv": list(argv),
            "pid": None,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "seconds": round(clock.monotonic() - started, 3),
            "timedOut": False,
            "unreaped": False,
            "wchan": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        stdout, stderr = proc.communicate(timeout=max(0.1, float(timeout)))
        return {
            "argv": list(argv),
            "pid": proc.pid,
            "returncode": proc.returncode,
            "stdout": stdout or "",
            "stderr": stderr or "",
            "seconds": round(clock.monotonic() - started, 3),
            "timedOut": False,
            "unreaped": False,
            "wchan": None,
            "error": None,
        }
    except subprocess.TimeoutExpired:
        wchan = read_proc_wchan(proc.pid)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        unreaped = False
        stdout = stderr = ""
        try:
            stdout, stderr = proc.communicate(timeout=1.0)
        except subprocess.TimeoutExpired:
            unreaped = True
            for stream in (proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        return {
            "argv": list(argv),
            "pid": proc.pid,
            "returncode": proc.returncode,
            "stdout": stdout or "",
            "stderr": stderr or "",
            "seconds": round(clock.monotonic() - started, 3),
            "timedOut": True,
            "unreaped": unreaped,
            "wchan": wchan,
            "error": "probe timed out",
        }


def bounded_smi_command(
    argv: list[str],
    timeout: float,
    *,
    cmd_runner: Callable[[list[str], float], dict] | None = None,
    time_mod=None,
) -> dict:
    """Run a bounded npu-smi probe command, retrying transient exit code 215."""
    runner = cmd_runner or bounded_host_command
    clock = time_mod or time
    backoffs = adapter_runtime.SMI_RETRY_BACKOFF_SECONDS
    retry_codes = adapter_runtime.SMI_TRANSIENT_RETRY_CODES
    result: dict | None = None
    for attempt in range(len(backoffs) + 1):
        result = runner(argv, timeout)
        if (
            result["error"] is None
            and not result["timedOut"]
            and not result["unreaped"]
            and result["returncode"] in retry_codes
            and attempt < len(backoffs)
        ):
            clock.sleep(backoffs[attempt])
            continue
        return result
    assert result is not None
    return result


def npu_mapping_from_output(text: str, device: str) -> tuple[int | None, str | None, str | None]:
    """Parse `npu-smi info -m` into `(npu_id, device_model, error)` for a physical card."""
    matches: list[tuple[int, str | None]] = []
    target = int(device)
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 4 and all(field.isdigit() for field in fields[:4]):
            if int(fields[3]) == target:
                model = " ".join(fields[4:]).strip() or None
                matches.append((int(fields[0]), model))
        elif len(fields) >= 3 and all(field.isdigit() for field in fields[:3]):
            if int(fields[2]) == target:
                model = " ".join(fields[3:]).strip() or None
                matches.append((int(fields[0]), model))
    unique_ids = sorted({npu_id for npu_id, _ in matches})
    if not unique_ids:
        return None, None, f"no Ascend NPU mapped for device index {device} in `npu-smi info -m`"
    if len(unique_ids) > 1:
        return None, None, f"physical device {device} is claimed by multiple npu-smi NPU IDs {unique_ids}"
    models = [model for _, model in matches if model]
    return unique_ids[0], (models[0] if models else None), None


def npu_id_from_mapping(text: str, device: str) -> tuple[int | None, str | None]:
    npu_id, _model, error = npu_mapping_from_output(text, device)
    return npu_id, error


def probe_npu_mapping(
    device: str,
    timeout: float,
    *,
    smi_runner: Callable[[list[str], float], dict] | None = None,
) -> dict:
    smi = adapter_runtime.smi_command()
    runner = smi_runner or bounded_smi_command
    result = runner([smi, "info", "-m"], timeout)
    base = {
        "kind": "mapping",
        "command": f"{smi} info -m",
        "probePid": result["pid"],
        "seconds": result["seconds"],
        "timedOut": result["timedOut"],
        "unreaped": result["unreaped"],
        "wchan": result["wchan"],
        "returncode": result["returncode"],
        "npuId": None,
        "deviceModel": None,
    }
    if result["error"] is not None or result["timedOut"] or result["unreaped"]:
        return {
            **base,
            "ok": False,
            "missing": False,
            "error": result["error"] or "mapping probe did not complete",
            "stderrTail": (result["stderr"] or "")[-500:],
        }
    if result["returncode"] != 0:
        return {
            **base,
            "ok": False,
            "missing": False,
            "error": f"mapping probe exited {result['returncode']}",
            "stderrTail": (result["stderr"] or result["stdout"] or "")[-500:],
        }
    npu_id, device_model, error = npu_mapping_from_output(result["stdout"], device)
    missing = bool(npu_id is None and error and error.startswith("no Ascend NPU mapped"))
    return {
        **base,
        "ok": npu_id is not None,
        "missing": missing,
        "npuId": npu_id,
        "deviceModel": device_model,
        "error": error,
    }


def health_kind(value: object) -> str:
    if value is None:
        return "unknown"
    token = re.sub(r"[^A-Za-z_]+", "_", str(value).strip()).strip("_").upper()
    if token in {"OK", "NORMAL", "HEALTHY", "GOOD"}:
        return "ok"
    if token in {"WARN", "WARNING"}:
        return "warning"
    if token == "ALARM":
        return "alarm"
    if token in {
        "ERROR", "FAULT", "FAULTY", "FAIL", "FAILED", "OFFLINE", "DOWN",
        "CRITICAL", "UNHEALTHY", "ABNORMAL", "NOT_OK", "NOTOK",
    }:
        return "fatal"
    return "unknown"


def health_value_from_health_output(text: str) -> str | None:
    match = _HEALTH_STATUS.search(text)
    return match.group(1).strip() if match else None


def health_value_from_info(text: str, npu_id: int) -> str | None:
    health: dict[int, str] = {}
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) >= 4 and cells[1].isdigit() and cells[2].startswith("Ascend"):
            health[int(cells[1])] = cells[3]
            continue
        if len(cells) >= 3:
            match = re.fullmatch(r"(\d+)\s+\S+", cells[1])
            if match and cells[2]:
                health.setdefault(int(match.group(1)), cells[2])
    return health.get(npu_id)


def probe_device_health(
    npu_id: int,
    timeout: float,
    *,
    smi_runner: Callable[[list[str], float], dict] | None = None,
) -> dict:
    smi = adapter_runtime.smi_command()
    runner = smi_runner or bounded_smi_command
    command = [smi, "info", "-t", "health", "-i", str(npu_id)]
    result = runner(command, timeout)
    base = {
        "kind": "health",
        "command": " ".join(command),
        "probePid": result["pid"],
        "seconds": result["seconds"],
        "timedOut": result["timedOut"],
        "unreaped": result["unreaped"],
        "wchan": result["wchan"],
        "returncode": result["returncode"],
        "healthValue": None,
        "healthKind": "unavailable",
        "source": "health",
    }
    if result["timedOut"] or result["unreaped"]:
        return {
            **base,
            "ok": False,
            "error": "device health probe timed out",
            "stderrTail": (result["stderr"] or "")[-500:],
        }
    if result["error"] is None and result["returncode"] == 0:
        value = health_value_from_health_output(result["stdout"])
        if value is not None:
            return {
                **base,
                "ok": True,
                "healthValue": value,
                "healthKind": health_kind(value),
            }

    fallback = runner([smi, "info"], timeout)
    fallback_base = {
        **base,
        "command": f"{smi} info",
        "probePid": fallback["pid"],
        "source": "info-table",
        "seconds": round(result["seconds"] + fallback["seconds"], 3),
        "timedOut": fallback["timedOut"],
        "unreaped": fallback["unreaped"],
        "wchan": fallback["wchan"],
        "returncode": fallback["returncode"],
    }
    if fallback["error"] is not None or fallback["timedOut"] or fallback["unreaped"]:
        return {
            **fallback_base,
            "ok": False,
            "error": fallback["error"] or "device health probe did not complete",
            "stderrTail": (fallback["stderr"] or "")[-500:],
        }
    if fallback["returncode"] != 0:
        return {
            **fallback_base,
            "ok": False,
            "error": f"device health probe exited {fallback['returncode']}",
            "stderrTail": (fallback["stderr"] or fallback["stdout"] or "")[-500:],
        }
    value = health_value_from_info(fallback["stdout"], npu_id)
    if value is None:
        return {
            **fallback_base,
            "ok": False,
            "error": f"device health table did not report NPU ID {npu_id}",
        }
    return {
        **fallback_base,
        "ok": True,
        "healthValue": value,
        "healthKind": health_kind(value),
    }


def probe_device_processes(
    npu_id: int,
    timeout: float,
    *,
    smi_runner: Callable[[list[str], float], dict] | None = None,
) -> dict:
    smi = adapter_runtime.smi_command()
    runner = smi_runner or bounded_smi_command
    command = [smi, "info", "-t", "proc-mem", "-i", str(npu_id)]
    result = runner(command, timeout)
    base = {
        "kind": "occupancy",
        "command": " ".join(command),
        "probePid": result["pid"],
        "seconds": result["seconds"],
        "timedOut": result["timedOut"],
        "unreaped": result["unreaped"],
        "wchan": result["wchan"],
        "returncode": result["returncode"],
        "processTableSeen": False,
        "source": "proc-mem",
    }
    if result["error"] is not None or result["timedOut"] or result["unreaped"]:
        return {
            **base,
            "ok": False,
            "error": result["error"] or "occupancy probe did not complete",
            "stderrTail": (result["stderr"] or "")[-500:],
        }
    if result["returncode"] == 0:
        if _PROC_MEM_NPU.search(result["stdout"]) is None:
            return {
                **base,
                "ok": False,
                "error": f"proc-mem output did not report NPU ID {npu_id}",
            }
        seen = "Process id" in result["stdout"] or "No process" in result["stdout"]
        processes = [
            {"pid": match.group(1), "name": match.group(2), "memoryMb": match.group(3)}
            for match in _PROC_MEM_LINE.finditer(result["stdout"])
        ]
        return {
            **base,
            "ok": seen,
            "processTableSeen": seen,
            "processes": processes,
            "error": None if seen else "proc-mem output had no process table",
        }

    if not adapter_runtime.is_proc_mem_unsupported(
        result["returncode"], result["stdout"], result["stderr"]
    ):
        return {
            **base,
            "ok": False,
            "error": f"occupancy probe exited {result['returncode']}",
            "stderrTail": (result["stderr"] or result["stdout"] or "")[-500:],
        }

    fallback = runner([smi, "info"], timeout)
    fallback_base = {
        **base,
        "command": f"{smi} info",
        "probePid": fallback["pid"],
        "source": "info-table",
        "seconds": round(result["seconds"] + fallback["seconds"], 3),
        "timedOut": fallback["timedOut"],
        "unreaped": fallback["unreaped"],
        "wchan": fallback["wchan"],
        "returncode": fallback["returncode"],
        "processTableSeen": False,
    }
    if fallback["error"] is not None or fallback["timedOut"] or fallback["unreaped"]:
        return {
            **fallback_base,
            "ok": False,
            "error": fallback["error"] or "occupancy probe did not complete",
            "stderrTail": (fallback["stderr"] or "")[-500:],
        }
    if fallback["returncode"] != 0:
        return {
            **fallback_base,
            "ok": False,
            "error": f"occupancy probe exited {fallback['returncode']}",
            "stderrTail": (fallback["stderr"] or fallback["stdout"] or "")[-500:],
        }
    try:
        processes = adapter_runtime.parse_processes_from_info(fallback["stdout"], npu_id)
    except adapter_runtime.BlockedEnv as exc:
        return {
            **fallback_base,
            "ok": False,
            "error": str(exc),
        }
    return {
        **fallback_base,
        "ok": True,
        "processTableSeen": True,
        "processes": processes,
        "error": None,
    }


def pid_has_token(pid: int, token: str, *, token_env: str = HEALTH_TOKEN_ENV) -> bool | None:
    try:
        environ = Path(f"/proc/{pid}/environ").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return None
    needle = f"{token_env}={token}".encode("utf-8")
    return needle in environ.split(b"\0")


def pid_owner_matches(pid: int) -> bool | None:
    try:
        return Path(f"/proc/{pid}").stat().st_uid == os.geteuid()
    except OSError:
        return None


def scan_token_pids(token: str, *, token_env: str = HEALTH_TOKEN_ENV) -> set[int]:
    found: set[int] = set()
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return found
    own_pid = os.getpid()
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == own_pid:
            continue
        try:
            if entry.stat().st_uid != os.geteuid():
                continue
        except OSError:
            continue
        if pid_has_token(pid, token, token_env=token_env) is True:
            found.add(pid)
    return found


def classify_device_processes(
    processes: list[dict],
    token: str,
    *,
    token_env: str = HEALTH_TOKEN_ENV,
) -> dict:
    own: list[int] = []
    external: list[int] = []
    unknown: list[int] = []
    stale: list[int] = []
    for row in processes:
        try:
            pid = int(row.get("pid", ""))
        except (TypeError, ValueError):
            continue
        if pid == os.getpid():
            continue
        stat = read_proc_stat(pid)
        if stat is None:
            stale.append(pid)
            continue
        if stat["state"] == "Z":
            continue
        if read_proc_comm(pid) in {"npu-smi", "npu_smi"}:
            # A concurrent SMI query is not a device workload.
            continue
        has_token = pid_has_token(pid, token, token_env=token_env)
        if has_token is True:
            own.append(pid)
        elif has_token is False:
            external.append(pid)
        elif pid_owner_matches(pid) is False:
            external.append(pid)
        else:
            unknown.append(pid)
    return {
        "own": sorted(set(own)),
        "external": sorted(set(external)),
        "unknown": sorted(set(unknown)),
        "stale": sorted(set(stale)),
    }


def kill_token_processes(
    token: str,
    *,
    grace_seconds: float = HEALTH_CLEANUP_GRACE_SECONDS,
    cleanup_seconds: float = HEALTH_CLEANUP_SECONDS,
    token_env: str = HEALTH_TOKEN_ENV,
    process_identity_fn: Callable[[int], dict | None] | None = None,
    time_mod=None,
) -> dict:
    """Signal only processes carrying this run's token, bounded and targeted."""
    clock = time_mod or time
    id_fn = process_identity_fn or process_identity
    started = clock.monotonic()
    seen: set[int] = set()
    sigterm: set[int] = set()
    sigkill: set[int] = set()

    def _alive() -> list[int]:
        alive: list[int] = []
        for pid in sorted(seen):
            stat = read_proc_stat(pid)
            if stat is None or stat["state"] == "Z":
                continue
            if pid_has_token(pid, token, token_env=token_env) is not True:
                continue
            alive.append(pid)
        return alive

    grace_end = started + max(0.0, grace_seconds)
    while True:
        seen.update(scan_token_pids(token, token_env=token_env))
        alive = _alive()
        if not alive:
            break
        now = clock.monotonic()
        if now >= grace_end:
            break
        for pid in alive:
            try:
                os.kill(pid, signal.SIGTERM)
                sigterm.add(pid)
            except (ProcessLookupError, PermissionError):
                pass
        clock.sleep(0.1)

    kill_end = clock.monotonic() + max(0.0, cleanup_seconds)
    while True:
        seen.update(scan_token_pids(token, token_env=token_env))
        alive = _alive()
        if not alive:
            break
        now = clock.monotonic()
        if now >= kill_end:
            break
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
                sigkill.add(pid)
            except (ProcessLookupError, PermissionError):
                pass
        clock.sleep(0.1)

    surviving = _alive()
    return {
        "attempted": bool(seen),
        "seconds": round(clock.monotonic() - started, 3),
        "pids": sorted(seen)[:20],
        "sigterm": sorted(sigterm)[:20],
        "sigkill": sorted(sigkill)[:20],
        "surviving": surviving[:20],
        "survivingProcesses": [
            identity
            for pid in surviving[:20]
            if (identity := id_fn(pid)) is not None
        ],
        "incomplete": bool(surviving),
    }


def retire_stuck_probe(pid: int) -> None:
    """Reap our own exited probe child without ever blocking on a D-state probe."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


class RunHealthMonitor:
    """Sample one run's card health and occupancy without owning it."""

    def __init__(
        self,
        *,
        device: str,
        mode: str,
        token: str,
        phase_getter: Callable[[], str | None] | None = None,
        external_limit: int | None = None,
        occupancy_policy: str = "exclusive",
        shared_max_ext_procs: int = SHARED_MAX_EXT_PROCS_DEFAULT,
        shared_max_hbm_mb: int = SHARED_MAX_HBM_MB_DEFAULT,
        allow_external_in_shared: bool = False,
        abort_on_external_occupancy: bool = False,
        abort_on_occupancy_unknown: bool = False,
        initial_unknown_signals: tuple[str, ...] = (),
        occupancy_unknown_label: str = "device occupancy",
        probe_interval: float = HEALTH_PROBE_INTERVAL_SECONDS,
        probe_timeout: float = HEALTH_PROBE_TIMEOUT_SECONDS,
        failure_limit: int = HEALTH_PROBE_FAILURE_LIMIT,
        fatal_limit: int = HEALTH_FATAL_CONFIRMATIONS,
        missing_limit: int = HEALTH_MISSING_CONFIRMATIONS,
        pid_rescan_seconds: float = HEALTH_PID_RESCAN_SECONDS,
        probe_mapping_fn: Callable[[str, float], dict] | None = None,
        probe_health_fn: Callable[[int, float], dict] | None = None,
        probe_processes_fn: Callable[[int, float], dict] | None = None,
        kill_token_fn: Callable[[str], dict] | None = None,
        process_identity_fn: Callable[[int], dict | None] | None = None,
        time_mod=None,
    ) -> None:
        self.device = device
        self.mode = mode
        self.token = token
        self.phase_getter = phase_getter
        self.occupancy_policy = occupancy_policy
        self.shared_max_ext_procs = max(1, int(shared_max_ext_procs))
        self.shared_max_hbm_mb = max(256, int(shared_max_hbm_mb))
        self.allow_external_in_shared = bool(allow_external_in_shared)
        self.abort_on_external_occupancy = bool(abort_on_external_occupancy)
        self.abort_on_occupancy_unknown = bool(abort_on_occupancy_unknown)
        self.occupancy_unknown_label = occupancy_unknown_label
        self._time = time_mod or time
        self._probe_mapping = probe_mapping_fn or probe_npu_mapping
        self._probe_health = probe_health_fn or probe_device_health
        self._probe_processes = probe_processes_fn or probe_device_processes
        self._kill_token = kill_token_fn or kill_token_processes
        self._process_identity = process_identity_fn or process_identity

        self.started = self._time.monotonic()
        self.probe_interval = max(0.01, float(probe_interval))
        self.probe_timeout = max(0.05, float(probe_timeout))
        self.failure_limit = max(1, int(failure_limit))
        self.fatal_limit = max(1, int(fatal_limit))
        self.external_limit = max(
            1,
            int(HEALTH_EXTERNAL_CONFIRMATIONS if external_limit is None else external_limit),
        )
        self.missing_limit = max(1, int(missing_limit))
        self.pid_rescan_seconds = max(0.05, float(pid_rescan_seconds))
        self.started_at = utc_timestamp()
        self.last_scan = 0.0
        self.known_pids: set[int] = set()
        self.last_probe_at = 0.0
        self.last_probe: dict | None = None
        self.last_mapping_check: dict | None = None
        self.npu_id: int | None = None
        self.health = "not_probed"
        self.health_unknown = False
        self.probe_failures = 0
        self.occupancy_failures = 0
        self.fatal_streak = 0
        self.non_ok_streak = 0
        self.missing_streak = 0
        self.external_streak = 0
        self.occupancy = "not_checked"
        self.own_pids: list[int] = []
        self.external_pids: list[int] = []
        self.unknown_pids: list[int] = []
        self.stuck_probes: dict[int, dict] = {}
        self.stuck_probe_history: set[int] = set()
        self.unknown_signals: set[str] = set(initial_unknown_signals)
        self.abort: dict | None = None
        self.cleanup_result: dict | None = None
        self.outcome = "running"

    def _phase_name(self) -> str | None:
        if self.phase_getter is None:
            return None
        try:
            return self.phase_getter()
        except Exception:
            return None

    def _refresh_processes(self, now: float) -> None:
        if now - self.last_scan >= self.pid_rescan_seconds:
            current = scan_token_pids(self.token)
            self.last_scan = now
        else:
            current = {
                pid for pid in self.known_pids
                if pid_has_token(pid, self.token) is True
            }
        self.known_pids = current

    def _abort_run(
        self,
        kind: str,
        reason: str,
        *,
        occupancy: str | None = None,
        health_unknown: bool = False,
    ) -> dict:
        if self.abort is None:
            self.abort = {
                "kind": kind,
                "reason": reason,
                "at": utc_timestamp(),
                "phase": self._phase_name(),
                "device": self.device,
                "npuId": self.npu_id,
                "occupancy": occupancy,
                "healthUnknown": bool(health_unknown),
                "stuckProbePids": sorted(self.stuck_probes)[:20],
            }
            self.health_unknown = self.health_unknown or health_unknown
        return self.abort

    def _note_stuck_probe(self, probe: dict) -> None:
        """Track a probe that survived SIGKILL so new probes are not stacked on it."""
        if not probe.get("unreaped"):
            return
        pid = probe.get("probePid")
        if not isinstance(pid, int):
            return
        identity = self._process_identity(pid)
        if identity is None:
            retire_stuck_probe(pid)
            return
        self.stuck_probes[pid] = identity
        self.stuck_probe_history.add(pid)
        self.unknown_signals.add("device_probe_unreaped")

    def _stuck_probe_alive(self) -> bool:
        active: dict[int, dict] = {}
        for pid, identity in self.stuck_probes.items():
            status = identity_status(identity)
            if status in {"alive", "unknown"}:
                active[pid] = identity
            else:
                retire_stuck_probe(pid)
        self.stuck_probes = active
        return bool(active)

    def _count_probe_failure(self, reason: str) -> None:
        self.probe_failures += 1
        if self.probe_failures >= self.failure_limit:
            self._abort_run(
                "probe_unavailable",
                f"device probe unavailable for {self.probe_failures} "
                f"consecutive attempts: {reason}",
                health_unknown=True,
            )

    def _note_missing_mapping(self, *, detail: str) -> None:
        self.missing_streak += 1
        self.probe_failures = 0
        self.health = "missing"
        if self.missing_streak >= self.missing_limit:
            self._abort_run(
                "device_missing",
                f"target device {self.device} is no longer mapped by "
                f"`npu-smi info -m` on {self.missing_streak} consecutive probes "
                f"({detail}); this run's work cannot be scheduled there",
                occupancy="missing",
            )

    def _recheck_mapping_after_failure(self) -> bool:
        """Distinguish a disappeared card from an unreadable health probe."""
        mapping = self._probe_mapping(self.device, self.probe_timeout)
        self.last_mapping_check = mapping
        self._note_stuck_probe(mapping)
        if mapping.get("ok"):
            self.npu_id = int(mapping["npuId"])
            self.missing_streak = 0
            return False
        if mapping.get("missing"):
            self._note_missing_mapping(detail=str(mapping.get("error")))
            return True
        self.missing_streak = 0
        return False

    def _probe(self) -> None:
        probe_timeout = self.probe_timeout
        if self._stuck_probe_alive():
            self.last_probe = {
                "at": utc_timestamp(),
                "kind": "probe_stuck",
                "probePids": sorted(self.stuck_probes)[:20],
                "error": "a previous probe did not exit after SIGKILL; "
                "new probes are suppressed",
            }
            self.health = "unknown"
            self._count_probe_failure(
                f"probe process(es) {sorted(self.stuck_probes)[:8]} did not exit"
            )
            return

        if self.npu_id is None:
            mapping = self._probe_mapping(self.device, probe_timeout)
            self.last_mapping_check = mapping
            self._note_stuck_probe(mapping)
            if not mapping.get("ok"):
                self.last_probe = {
                    "at": utc_timestamp(),
                    "npuId": None,
                    "healthKind": "missing" if mapping.get("missing") else "unavailable",
                    "mapping": mapping,
                    "error": mapping.get("error"),
                }
                if mapping.get("missing"):
                    self._note_missing_mapping(detail=str(mapping.get("error")))
                else:
                    self.missing_streak = 0
                    self._count_probe_failure(str(mapping.get("error")))
                return
            self.npu_id = int(mapping["npuId"])
            self.missing_streak = 0

        health = self._probe_health(self.npu_id, probe_timeout)
        self._note_stuck_probe(health)
        row: dict = {
            "at": utc_timestamp(),
            "npuId": self.npu_id,
            "health": health,
        }
        self.last_probe = row
        kind = health.get("healthKind")
        if kind == "ok":
            self.probe_failures = 0
            self.fatal_streak = 0
            self.non_ok_streak = 0
            self.missing_streak = 0
            self.health = "ok"
        elif kind == "fatal":
            self.fatal_streak += 1
            self.probe_failures = 0
            self.non_ok_streak = 0
            self.missing_streak = 0
            self.health = "fatal"
            if self.fatal_streak >= self.fatal_limit:
                self._abort_run(
                    "device_error",
                    "device health reports "
                    f"{health.get('healthValue')!r} for NPU {self.npu_id} "
                    f"on {self.fatal_streak} consecutive probes",
                )
                return
        elif health.get("ok") and health.get("healthValue") is not None:
            self.probe_failures = 0
            self.fatal_streak = 0
            self.missing_streak = 0
            self.non_ok_streak += 1
            self.health = "non_ok"
            self.unknown_signals.add("device_health_non_ok")
        else:
            self.fatal_streak = 0
            self.non_ok_streak = 0
            self.health = "unknown"
            if health.get("unreaped"):
                self._count_probe_failure(str(health.get("error")))
                return
            if self._recheck_mapping_after_failure():
                return
            self._count_probe_failure(
                str(health.get("error") or health.get("healthValue"))
            )
            return

        occupancy = self._probe_processes(self.npu_id, probe_timeout)
        self._note_stuck_probe(occupancy)
        row["occupancy"] = occupancy
        if not occupancy.get("ok"):
            self.occupancy = "unknown"
            self.occupancy_failures += 1
            self.unknown_signals.add("device_occupancy_unavailable")
            if self.abort_on_occupancy_unknown and self.occupancy_failures >= self.failure_limit:
                self._abort_run(
                    "occupancy_unknown",
                    f"{self.occupancy_unknown_label} could not be observed for "
                    f"{self.occupancy_failures} consecutive attempts: "
                    f"{occupancy.get('error')}",
                    occupancy="unknown",
                    health_unknown=True,
                )
            return

        self.occupancy_failures = 0
        classes = classify_device_processes(
            list(occupancy.get("processes") or []), self.token
        )
        self.own_pids = classes["own"]
        self.external_pids = classes["external"]
        self.unknown_pids = classes["unknown"]
        if self.unknown_pids:
            self.unknown_signals.add("device_process_environ_unreadable")
        if self.external_pids:
            self.occupancy = f"shared({len(self.external_pids)})"
        elif self.unknown_pids:
            self.occupancy = "unknown"
        elif self.own_pids:
            self.occupancy = "own"
        else:
            self.occupancy = "free"

        if self.external_pids:
            if self.occupancy_policy == "shared_quiet":
                if self.allow_external_in_shared:
                    self.external_streak = 0
                else:
                    ext_pid_strs = {str(pid) for pid in self.external_pids}
                    ext_mem_mb = 0
                    for proc_row in occupancy.get("processes") or []:
                        if str(proc_row.get("pid") or "").strip() in ext_pid_strs:
                            try:
                                ext_mem_mb += int(proc_row.get("memoryMb") or 0)
                            except (TypeError, ValueError):
                                pass
                    if (
                        ext_mem_mb > self.shared_max_hbm_mb
                        or len(self.external_pids) > self.shared_max_ext_procs + 4
                    ):
                        self.external_streak += 1
                        if self.abort_on_external_occupancy and self.external_streak >= self.external_limit:
                            self._abort_run(
                                "external_occupancy",
                                f"{self.mode.upper()} under shared_quiet exceeded heavy contention "
                                f"limit ({len(self.external_pids)} procs, {ext_mem_mb}MB > "
                                f"{self.shared_max_ext_procs + 4} procs / {self.shared_max_hbm_mb}MB) "
                                f"on NPU {self.npu_id} for {self.external_streak} consecutive probes",
                                occupancy=f"shared({len(self.external_pids)})",
                            )
                    else:
                        self.external_streak = 0
            else:
                self.external_streak += 1
                if self.abort_on_external_occupancy and self.external_streak >= self.external_limit:
                    self._abort_run(
                        "external_occupancy",
                        f"{self.mode.upper()} lost exclusivity after the lease opened: external device "
                        f"process(es) {self.external_pids[:8]} remained on NPU {self.npu_id} "
                        f"for {self.external_streak} consecutive probes",
                        occupancy=f"shared({len(self.external_pids)})",
                    )
        else:
            self.external_streak = 0

    def poll(self) -> dict | None:
        now = self._time.monotonic()
        self._refresh_processes(now)
        if self.known_pids and now - self.last_probe_at >= self.probe_interval:
            self.last_probe_at = now
            self._probe()
        return self.abort

    def cleanup_probes(self) -> dict:
        """Stop and reap our own stuck probes; never touches workload processes."""
        started = self._time.monotonic()
        pids = sorted(self.stuck_probes)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = started + 1.0
        while self._time.monotonic() < deadline:
            if not self._stuck_probe_alive():
                break
            self._time.sleep(0.05)
        remaining = sorted(self.stuck_probes)
        for pid in remaining:
            retire_stuck_probe(pid)
        return {
            "pids": pids[:20],
            "remaining": remaining[:20],
            "seconds": round(self._time.monotonic() - started, 3),
        }

    def cleanup(self, *, aborted: bool) -> dict:
        result = self._kill_token(self.token)
        result["probeCleanup"] = self.cleanup_probes()
        self.cleanup_result = result
        if aborted:
            self.outcome = "aborted"
        elif result.get("surviving"):
            self.outcome = "cleanup_incomplete"
        return result

    def finish(self, outcome: str, *, force: bool = False) -> None:
        if force or self.outcome == "running":
            self.outcome = outcome

    def snapshot(self) -> dict:
        data: dict = {
            "enabled": True,
            "mode": self.mode,
            "device": self.device,
            "npuId": self.npu_id,
            "startedAt": self.started_at,
            "probeIntervalSeconds": self.probe_interval,
            "probeTimeoutSeconds": self.probe_timeout,
            "health": self.health,
            "healthUnknown": bool(self.health_unknown),
            "occupancy": self.occupancy,
            "probeFailures": self.probe_failures,
            "occupancyFailures": self.occupancy_failures,
            "fatalHealthStreak": self.fatal_streak,
            "nonOkHealthStreak": self.non_ok_streak,
            "missingMappingStreak": self.missing_streak,
            "externalOccupancyStreak": self.external_streak,
            "ownProcessCount": len(self.known_pids),
            "ownPids": sorted(self.known_pids)[:20],
            "externalProcessCount": len(self.external_pids),
            "externalPids": list(self.external_pids)[:20],
            "unknownProcessCount": len(self.unknown_pids),
            "unknownPids": list(self.unknown_pids)[:20],
            "stuckProbePids": sorted(self.stuck_probes)[:20],
            "stuckProbePidsObserved": sorted(self.stuck_probe_history)[:20],
            "lastProbe": self.last_probe,
            "lastMappingCheck": self.last_mapping_check,
            "unknownSignals": sorted(self.unknown_signals),
            "outcome": self.outcome,
        }
        if self.abort is not None:
            data["abort"] = dict(self.abort)
        if self.cleanup_result is not None:
            data["cleanup"] = dict(self.cleanup_result)
        return data


def run_host_bash_monitored(
    command: str,
    *,
    mode: str,
    device: str,
    monitor_sink: dict,
    phase_getter: Callable[[], str | None] | None = None,
    lease_path: str | None = None,
    external_probe_limit: int | None = None,
    occupancy_policy: str = "exclusive",
    shared_max_ext_procs: int = SHARED_MAX_EXT_PROCS_DEFAULT,
    shared_max_hbm_mb: int = SHARED_MAX_HBM_MB_DEFAULT,
    allow_external_in_shared: bool = False,
    abort_on_external_occupancy: bool = False,
    abort_on_occupancy_unknown: bool = False,
    pre_release_intrusion_check: bool = False,
    initial_unknown_signals: tuple[str, ...] = (),
    monitor_cls: type[RunHealthMonitor] | None = None,
    kill_token_fn: Callable[[str], dict] | None = None,
    quarantine_cleanup_fn: Callable[..., dict] | None = None,
    time_mod=None,
    health_poll_seconds: float = HEALTH_POLL_SECONDS,
    deadline_sweep_grace_seconds: float = HEALTH_DEADLINE_SWEEP_GRACE_SECONDS,
    deadline_exit_seconds: float = HEALTH_DEADLINE_EXIT_SECONDS,
    worker_join_seconds: float = HEALTH_WORKER_JOIN_SECONDS,
    error_cls: type[Exception] = DeviceRuntimeError,
    thread_name: str | None = None,
    **kwargs,
) -> subprocess.CompletedProcess[str]:
    """Run one host command while sampling this run's card health."""
    clock = time_mod or time
    kill_fn = kill_token_fn or kill_token_processes
    q_cleanup_fn = quarantine_cleanup_fn or quarantine_cleanup
    token = secrets.token_hex(16)
    child_env = dict(kwargs.pop("env", None) or os.environ)
    child_env[HEALTH_TOKEN_ENV] = token
    kwargs["env"] = child_env
    if monitor_cls is not None:
        monitor = monitor_cls(
            device=device,
            mode=mode,
            token=token,
            phase_getter=phase_getter,
            external_limit=external_probe_limit,
            occupancy_policy=occupancy_policy,
            shared_max_ext_procs=shared_max_ext_procs,
            shared_max_hbm_mb=shared_max_hbm_mb,
            allow_external_in_shared=allow_external_in_shared,
        )
    else:
        monitor = RunHealthMonitor(
            device=device,
            mode=mode,
            token=token,
            phase_getter=phase_getter,
            external_limit=external_probe_limit,
            occupancy_policy=occupancy_policy,
            shared_max_ext_procs=shared_max_ext_procs,
            shared_max_hbm_mb=shared_max_hbm_mb,
            allow_external_in_shared=allow_external_in_shared,
            abort_on_external_occupancy=abort_on_external_occupancy,
            abort_on_occupancy_unknown=abort_on_occupancy_unknown,
            initial_unknown_signals=initial_unknown_signals,
            time_mod=clock,
        )
    resolved_lease = lease_path
    if resolved_lease is None:
        resolved_lease = os.environ.get("AGENT_GATES_DEVICE_LEASE_PATH", "").strip() or None
    lease_resource = os.environ.get(
        "AGENT_GATES_DEVICE_LEASE_RESOURCE", f"npu:{device}"
    ).strip()
    result: dict = {}
    started = clock.monotonic()
    run_timeout = kwargs.get("timeout")
    deadline = (
        started + float(run_timeout)
        if isinstance(run_timeout, (int, float)) and float(run_timeout) > 0
        else None
    )
    deadline_sweep: dict | None = None
    deadline_exit_at: float | None = None
    deadline_unreapable = False

    def _runner() -> None:
        try:
            result["completed"] = adapter_runtime.run_host_bash(command, **kwargs)
        except BaseException as exc:  # re-raised in the calling thread
            result["error"] = exc

    thread = threading.Thread(
        target=_runner,
        name=thread_name or f"agent-gates-health-run-{os.getpid()}",
        daemon=True,
    )
    thread.start()

    def _cleanup(aborted: bool, reason: str) -> dict:
        if monitor.cleanup_result is not None:
            return monitor.cleanup_result
        cleanup = monitor.cleanup(aborted=aborted)
        cleanup["workerJoined"] = not thread.is_alive()
        cleanup["quarantine"] = q_cleanup_fn(
            cleanup,
            lease_path=resolved_lease,
            resource=lease_resource,
            device=device,
            token=token,
            phase=monitor._phase_name(),
            reason=reason,
        )
        if deadline_sweep is not None:
            cleanup["deadlineSweep"] = deadline_sweep
        monitor.cleanup_result = cleanup
        return cleanup

    def _quarantine_note(cleanup: dict) -> str:
        quarantine = cleanup.get("quarantine") or {}
        if quarantine.get("written"):
            return (
                f"; card quarantined for successors: {quarantine.get('path')} "
                f"(reason={quarantine.get('reason')})"
            )
        if quarantine.get("writeError"):
            return f"; quarantine marker could not be written: {quarantine.get('writeError')}"
        return ""

    try:
        while True:
            thread.join(timeout=max(0.01, float(health_poll_seconds)))
            if not thread.is_alive():
                break
            if (
                deadline is not None
                and deadline_sweep is None
                and clock.monotonic()
                >= deadline + max(0.0, float(deadline_sweep_grace_seconds))
            ):
                deadline_sweep = kill_fn(token)
                deadline_exit_at = (
                    clock.monotonic()
                    + max(0.0, float(deadline_exit_seconds))
                )
            if (
                deadline_exit_at is not None
                and thread.is_alive()
                and clock.monotonic() >= deadline_exit_at
            ):
                abort_reason = (
                    "recipe deadline exceeded and this run's process cleanup "
                    "could not complete within "
                    f"{deadline_exit_seconds}s after the deadline sweep"
                )
                cleanup = _cleanup(True, abort_reason)
                cleanup["workerJoined"] = False
                monitor.finish("deadline_unreclaimable", force=True)
                monitor_sink.update(monitor.snapshot())
                quarantine = cleanup.get("quarantine") or {}
                deadline_unreapable = True
                raise error_cls(
                    f"host command did not exit within {run_timeout}s and its "
                    f"remaining processes could not be reaped: "
                    f"{cleanup.get('surviving')}"
                    + _quarantine_note(cleanup),
                    category="infra",
                    occupancy=(
                        "quarantined" if quarantine.get("written") else None
                    ),
                )
            if monitor.poll() is not None:
                if not thread.is_alive():
                    break
                abort = monitor.abort or {}
                cleanup = _cleanup(
                    True,
                    f"runtime health abort ({abort.get('kind')}) in phase "
                    f"{abort.get('phase') or 'unknown'}",
                )
                thread.join(timeout=max(0.0, float(worker_join_seconds)))
                cleanup["workerJoined"] = not thread.is_alive()
                monitor_sink.update(monitor.snapshot())
                completed = result.get("completed")
                tail = ""
                if completed is not None:
                    tail = (getattr(completed, "stderr", "") or "")[-1500:]
                category = (
                    "occupancy"
                    if abort.get("kind") in {"external_occupancy", "occupancy_unknown"}
                    else "environment"
                )
                message = (
                    f"runtime health abort ({abort.get('kind')}) in phase "
                    f"{abort.get('phase') or 'unknown'} on device {device} "
                    f"(npu {monitor.npu_id}): {abort.get('reason')}"
                )
                if cleanup.get("surviving"):
                    message += (
                        f"; process cleanup incomplete: {cleanup.get('surviving')}"
                    )
                message += _quarantine_note(cleanup)
                if tail.strip():
                    message += f"; last stderr: {tail.strip()}"
                err = error_cls(
                    message,
                    category=category,
                    occupancy=abort.get("occupancy"),
                )
                err.completed = completed
                err.completed_returncode = getattr(completed, "returncode", None)
                raise err
    except KeyboardInterrupt:
        _cleanup(True, "interrupted by KeyboardInterrupt")
        thread.join(timeout=max(0.0, float(worker_join_seconds)))
        monitor_sink.update(monitor.snapshot())
        raise
    except BaseException:
        _cleanup(True, "run ended by an exception")
        if not deadline_unreapable:
            thread.join(timeout=max(0.0, float(worker_join_seconds)))
        monitor_sink.update(monitor.snapshot())
        raise

    if "error" in result:
        error = result["error"]
        if not isinstance(error, KeyboardInterrupt):
            cleanup = _cleanup(False, f"runner error ({type(error).__name__})")
            cleanup["workerJoined"] = not thread.is_alive()
        monitor.finish("runner_error")
        monitor_sink.update(monitor.snapshot())
        raise error
    completed = result["completed"]
    if pre_release_intrusion_check and monitor.known_pids:
        monitor._probe()
        if monitor.abort is not None and monitor.abort.get("kind") == "external_occupancy":
            abort = monitor.abort
            cleanup = _cleanup(True, f"post-run intrusion fence ({abort.get('kind')})")
            monitor_sink.update(monitor.snapshot())
            err = error_cls(
                f"runtime health abort ({abort.get('kind')}) before window release on device "
                f"{device} (npu {monitor.npu_id}): {abort.get('reason')}"
                + _quarantine_note(cleanup),
                category="occupancy",
                occupancy=abort.get("occupancy"),
            )
            err.completed = completed
            err.completed_returncode = getattr(completed, "returncode", None)
            raise err
    cleanup = _cleanup(
        False, f"host command finished (exit {completed.returncode})"
    )
    cleanup["workerJoined"] = not thread.is_alive()
    if cleanup.get("surviving"):
        monitor.finish("cleanup_incomplete")
        monitor_sink.update(monitor.snapshot())
        err = error_cls(
            "host command finished but this run's processes could not be "
            f"terminated before releasing the device window: {cleanup.get('surviving')}"
            + _quarantine_note(cleanup),
            category="infra",
            occupancy="quarantined" if (cleanup.get("quarantine") or {}).get("written") else None,
        )
        err.completed = completed
        err.completed_returncode = getattr(completed, "returncode", None)
        raise err
    monitor.finish("completed")
    monitor_sink.update(monitor.snapshot())
    return completed
