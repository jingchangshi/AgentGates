"""Two-layer Ascend NPU device probe (L0 passive + L1 active inside device lease).

L0 passive probe is strictly read-only (`npu-smi`, quarantine markers, and
non-blocking flock availability; zero compute context).

L1 active probe executes ONLY when enabled and ONLY inside an already-acquired
device lease (`open_device_window()` or `Engine.run()`), using an isolated
subprocess (`start_new_session=True`, `PYTHONNOUSERSITE=1`, CANN/Conda init,
post-init `ASCEND_RT_VISIBLE_DEVICES=<physical_id>`) without touching
unauthorized cards or falling back to CPU.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tempfile
import time
from typing import Any, Callable

from . import adapter_runtime, api_types as api, device_runtime, locking
from .machine_env import is_device_adapter
from .config import Config, ConfigError, ProbeConfig
from .executor import file_reference, now

PROBE_RUNNER_SCRIPT = Path(__file__).resolve().parent / "probes" / "torch_npu_probe.py"

ACTIVE_PROBE_CONFIG_PATH_ENV = "AGENT_GATES_ACTIVE_PROBE_CONFIG_PATH"
ACTIVE_PROBE_ARTIFACT_DIR_ENV = "AGENT_GATES_ACTIVE_PROBE_ARTIFACT_DIR"
ACTIVE_PROBE_DEADLINE_ENV = "AGENT_GATES_DEADLINE_EPOCH"
ACTIVE_PROBE_MODEL_ENV = "AGENT_GATES_ACTIVE_PROBE_MODEL"
ACTIVE_PROBE_ENV_KEYS = (
    ACTIVE_PROBE_CONFIG_PATH_ENV,
    ACTIVE_PROBE_ARTIFACT_DIR_ENV,
    ACTIVE_PROBE_DEADLINE_ENV,
    ACTIVE_PROBE_MODEL_ENV,
)


@contextmanager
def _smi_env(config: Config | None):
    if config is None or not getattr(config.devices, "smi_command", None):
        yield
        return
    if (os.environ.get("AGENT_GATES_SMI_COMMAND") or "").strip():
        yield
        return
    os.environ["AGENT_GATES_SMI_COMMAND"] = config.devices.smi_command
    try:
        yield
    finally:
        os.environ.pop("AGENT_GATES_SMI_COMMAND", None)


def validate_probe_environment(
    probe_config: ProbeConfig,
    *,
    field_prefix: str = "devices.probe",
) -> None:
    """Fail-closed static validation when active device probe is enabled."""
    if not probe_config.enabled:
        return
    if probe_config.python is None:
        raise ConfigError(f"{field_prefix}.python", "missing required field when probe is enabled")
    py_path = Path(probe_config.python)
    if not py_path.is_absolute() or ".." in py_path.parts:
        raise ConfigError(f"{field_prefix}.python", "must be an absolute path without '..'")
    if not py_path.is_file():
        raise ConfigError(f"{field_prefix}.python", f"probe python does not exist: {py_path}")
    if not os.access(py_path, os.X_OK):
        raise ConfigError(f"{field_prefix}.python", f"probe python is not executable: {py_path}")

    if probe_config.probe_type == "torch-npu":
        if probe_config.cann_setup is None:
            raise ConfigError(
                f"{field_prefix}.cann_setup",
                "missing required field when torch-npu probe is enabled",
            )
    if probe_config.cann_setup is not None:
        cann = Path(probe_config.cann_setup)
        if cann.is_symlink() or not cann.is_file():
            raise ConfigError(
                f"{field_prefix}.cann_setup",
                f"cann_setup must name an existing regular file: {cann}",
            )
    if probe_config.conda_sh is not None:
        conda_sh = Path(probe_config.conda_sh)
        if conda_sh.is_symlink() or not conda_sh.is_file():
            raise ConfigError(
                f"{field_prefix}.conda_sh",
                f"conda_sh must name an existing regular file: {conda_sh}",
            )
        if not probe_config.conda_env:
            raise ConfigError(f"{field_prefix}.conda_env", "conda_env is required with conda_sh")


def _check_lease_available(lease_file: Path, *, shared: bool) -> bool:
    fd = locking.open_lock_file(lease_file, shared=shared)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
    finally:
        os.close(fd)


def run_passive_probe(
    device_id: str | int,
    *,
    config: Config | None = None,
    workspace_id: str | None = None,
    device_lock_root: Path | None = None,
    timeout: float = 5.0,
    smi_runner: Callable[[list[str], float], dict] | None = None,
    lease_check_fn: Callable[[Path, bool], bool] | None = None,
    allow_alarm_for_active: bool = False,
) -> dict[str, Any]:
    """Run L0 read-only passive probe for one physical NPU card."""
    started = time.monotonic()
    raw_dev = str(device_id)
    if not re.fullmatch(r"[0-9]+", raw_dev):
        return {
            "layer": "L0",
            "deviceId": raw_dev,
            "authorized": False,
            "exists": False,
            "npuId": None,
            "deviceModel": None,
            "health": None,
            "healthKind": "unavailable",
            "requiresActiveProbe": False,
            "occupancy": "unknown",
            "processes": [],
            "policyCompliant": False,
            "quarantine": {"blocked": False, "cleared": False, "path": None, "reason": None},
            "leaseAvailable": None,
            "leaseResource": f"npu:{raw_dev}",
            "leasePath": None,
            "ok": False,
            "status": "BLOCKED_ENV",
            "classification": "invalid_device_id",
            "retryable": False,
            "error": f"device_id must be a nonnegative decimal ID, got {raw_dev!r}",
            "elapsedSeconds": round(time.monotonic() - started, 3),
        }

    dev_str = str(int(raw_dev))
    authorized = True
    auth_error: str | None = None
    require_exclusive = False
    dev_lock_dir = device_lock_root
    if config is not None:
        require_exclusive = bool(config.devices.require_exclusive)
        if dev_lock_dir is None:
            dev_lock_dir = config.devices.device_lock_root
        if not config.devices.permits(dev_str):
            authorized = False
            auth_error = f"device {dev_str} is excluded by devices.allowed_npu_devices"
        elif workspace_id is not None:
            ws = config.workspace(workspace_id)
            if not ws.permits_device(dev_str):
                authorized = False
                auth_error = (
                    f"device {dev_str} is excluded by workspaces.{workspace_id}.allowed_npu_devices"
                )
    if dev_lock_dir is None:
        dev_lock_dir = locking.device_lock_root()
    lease_resource = f"npu:{dev_str}"
    lease_file = locking.lock_path(lease_resource, dev_lock_dir)
    shared = locking.is_shared_device_lock_root(dev_lock_dir)

    base: dict[str, Any] = {
        "layer": "L0",
        "deviceId": dev_str,
        "authorized": authorized,
        "exists": False,
        "npuId": None,
        "deviceModel": None,
        "health": None,
        "healthKind": "unavailable",
        "requiresActiveProbe": False,
        "occupancy": "unknown",
        "processes": [],
        "policyCompliant": False,
        "quarantine": {"blocked": False, "cleared": False, "path": str(device_runtime.quarantine_path(lease_file)), "reason": None},
        "leaseAvailable": None,
        "leaseResource": lease_resource,
        "leasePath": str(lease_file),
        "ok": False,
        "status": "BLOCKED_ENV",
        "classification": None,
        "retryable": False,
        "error": None,
        "elapsedSeconds": 0.0,
    }

    if not authorized:
        base.update(
            classification="device_not_authorized",
            retryable=False,
            error=auth_error,
            elapsedSeconds=round(time.monotonic() - started, 3),
        )
        return base

    # Check existing quarantine marker first (read-only/self-clearing if PIDs are dead).
    quarantine = device_runtime.read_quarantine(lease_file)
    if quarantine is not None:
        base["quarantine"] = {
            "blocked": bool(quarantine.get("blocked")),
            "cleared": bool(quarantine.get("cleared")),
            "path": quarantine.get("path"),
            "reason": quarantine.get("reason"),
        }
        if quarantine.get("blocked"):
            base.update(
                occupancy="quarantined",
                classification="device_quarantined",
                retryable=True,
                error=device_runtime.quarantine_block_message(lease_resource, quarantine),
                elapsedSeconds=round(time.monotonic() - started, 3),
            )
            return base

    with _smi_env(config):
        mapping = device_runtime.probe_npu_mapping(dev_str, timeout, smi_runner=smi_runner)
        if not mapping.get("ok"):
            err = str(mapping.get("error") or "device mapping probe failed")
            low = err.lower()
            if mapping.get("missing"):
                classification, retryable = "device_missing", True
            elif "filenotfounderror" in low or "no such file" in low or "smi tool not found" in low:
                classification, retryable = "non_device_host_tool_missing", False
            else:
                classification, retryable = "probe_unavailable", True
            base.update(
                classification=classification,
                retryable=retryable,
                error=err,
                elapsedSeconds=round(time.monotonic() - started, 3),
            )
            return base

        npu_id = int(mapping["npuId"])
        base["exists"] = True
        base["npuId"] = npu_id
        base["deviceModel"] = mapping.get("deviceModel")

        health = device_runtime.probe_device_health(npu_id, timeout, smi_runner=smi_runner)
        base["health"] = health.get("healthValue")
        base["healthKind"] = health.get("healthKind")
        h_kind = str(health.get("healthKind") or "").strip().lower()
        h_val = str(health.get("healthValue") or "").strip().upper()
        is_hard_fatal = h_kind == "fatal"
        is_alarm = h_kind == "alarm" or h_val == "ALARM"
        if not health.get("ok") or is_hard_fatal:
            err = str(
                health.get("error")
                or f"device health reports {health.get('healthValue')!r} for NPU {npu_id}"
            )
            classification = "device_error" if is_hard_fatal else "probe_unavailable"
            base.update(
                classification=classification,
                retryable=True,
                error=err,
                elapsedSeconds=round(time.monotonic() - started, 3),
            )
            return base
        if is_alarm:
            base["requiresActiveProbe"] = True

        proc_res = device_runtime.probe_device_processes(npu_id, timeout, smi_runner=smi_runner)
        if not proc_res.get("ok"):
            base["occupancy"] = "unknown"
            if require_exclusive:
                base.update(
                    classification="occupancy_unknown",
                    retryable=True,
                    error=str(proc_res.get("error") or "device occupancy unknown"),
                    elapsedSeconds=round(time.monotonic() - started, 3),
                )
                return base
        else:
            procs = list(proc_res.get("processes") or [])
            base["processes"] = procs
            occ = "free" if not procs else f"shared({len(procs)})"
            base["occupancy"] = occ
            if require_exclusive and procs:
                base.update(
                    policyCompliant=False,
                    classification="external_occupancy",
                    retryable=True,
                    error=f"device {lease_resource} is {occ} and require_exclusive_device is set",
                    elapsedSeconds=round(time.monotonic() - started, 3),
                )
                return base

    base["policyCompliant"] = True

    lease_fn = lease_check_fn or (lambda p, s: _check_lease_available(p, shared=s))
    lease_ok = lease_fn(lease_file, shared)
    base["leaseAvailable"] = bool(lease_ok)
    if not lease_ok:
        base.update(
            classification="device_lease_busy",
            retryable=True,
            error=f"device lease {lease_resource} is currently held by another run",
            elapsedSeconds=round(time.monotonic() - started, 3),
        )
        return base

    if base["requiresActiveProbe"] and not allow_alarm_for_active:
        base.update(
            ok=False,
            status="BLOCKED_ENV",
            classification="alarm_requires_active_probe",
            retryable=True,
            error=(
                f"device health reports {base['health']!r} for NPU {npu_id}; "
                "active compute probe required to confirm usability"
            ),
            elapsedSeconds=round(time.monotonic() - started, 3),
        )
        return base

    base.update(
        ok=True,
        status="PASS",
        classification="alarm_pending_active_probe" if base["requiresActiveProbe"] else "pass",
        retryable=False,
        error=None,
        elapsedSeconds=round(time.monotonic() - started, 3),
    )
    return base


def _build_active_probe_bash(
    *,
    probe_config: ProbeConfig,
    physical_device_id: str,
) -> str:
    """Build isolated bash command that initializes CANN/Conda BEFORE exporting visible card."""
    lines = [
        "set -e",
        "unset PYTHONPATH PYTHONHOME",
    ]
    if probe_config.cann_setup is not None:
        lines.append("set +u")
        lines.append(f"source {shlex.quote(str(probe_config.cann_setup))}")
        lines.append("set -u")
    if probe_config.conda_env:
        if probe_config.conda_sh is not None:
            lines.append("set +u")
            lines.append(f"source {shlex.quote(str(probe_config.conda_sh))}")
            lines.append(f"conda activate {shlex.quote(str(probe_config.conda_env))}")
            lines.append("set -u")
        else:
            env_path = Path(probe_config.conda_env)
            if env_path.is_absolute() and (env_path / "bin").is_dir():
                lines.append(f'export PATH={shlex.quote(str(env_path / "bin"))}:"$PATH"')
            else:
                lines.extend([
                    'CONDA_BASE=$(conda info --base 2>/dev/null) || { echo "conda unavailable" >&2; exit 75; }',
                    "set +u",
                    'source "$CONDA_BASE/etc/profile.d/conda.sh"',
                    f"conda activate {shlex.quote(str(probe_config.conda_env))}",
                    "set -u",
                ])
    # Export ASCEND_RT_VISIBLE_DEVICES strictly AFTER CANN + Conda init so neither can override it.
    lines.append(f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(str(physical_device_id))}")
    lines.append("export PYTHONNOUSERSITE=1")
    cmd_parts = [
        shlex.quote(str(probe_config.python)),
        "-s",
        shlex.quote(str(PROBE_RUNNER_SCRIPT)),
        "--probe-type",
        shlex.quote(str(probe_config.probe_type)),
        "--physical-device-id",
        shlex.quote(str(physical_device_id)),
    ]
    if probe_config.bf16_gemm:
        cmd_parts.append("--bf16-gemm")
    lines.append("exec " + " ".join(cmd_parts))
    return "\n".join(lines)


def _write_file_and_ref(path: Path, content: str) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o600)
    return file_reference(path)


def _clean_probe_env(temp_root: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TZ", "AGENT_GATES_PYPTO_PROBE_MODULE"):
        if key in os.environ:
            env[key] = os.environ[key]
    ascend_work = temp_root / "ascend_work"
    ascend_work.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TEMP", "TMP"):
        env[key] = str(temp_root)
    env["ASCEND_WORK_PATH"] = str(ascend_work)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run_active_probe(
    device_id: str | int,
    *,
    probe_config: ProbeConfig,
    lease_info: dict[str, Any],
    remaining_deadline: float | None = None,
    artifacts_dir: str | Path | None = None,
    device_model: str | None = None,
    config: Config | None = None,
    time_mod=None,
) -> dict[str, Any]:
    """Run L1 active compute probe inside an already-held device lease."""
    clock = time_mod or time
    started_at = now()
    started = clock.monotonic()
    physical_id = str(int(str(device_id)))
    lease_path = lease_info.get("path")
    lease_resource = lease_info.get("resource") or f"npu:{physical_id}"
    reused_for_gate = bool(lease_info.get("reusedForGate", False))
    held_across_gate = bool(lease_info.get("heldAcrossGate", False))
    lease_inode: int | None = None
    if lease_path:
        try:
            lease_inode = int(Path(lease_path).stat().st_ino)
        except OSError:
            lease_inode = None

    resolved_model = device_model
    if resolved_model is None:
        resolved_model = os.environ.get(ACTIVE_PROBE_MODEL_ENV, "").strip() or None
    if resolved_model is None and (
        os.environ.get("AGENT_GATES_SMI_COMMAND")
        or (config is not None and config.devices.smi_command != "npu-smi")
    ):
        with _smi_env(config):
            mapping = device_runtime.probe_npu_mapping(physical_id, 5.0)
            if mapping.get("ok"):
                resolved_model = mapping.get("deviceModel")

    result: dict[str, Any] = {
        "enabled": True,
        "probeType": probe_config.probe_type,
        "physicalDeviceId": physical_id,
        "logicalDeviceId": 0,
        "deviceModel": resolved_model,
        "cannVersion": None,
        "pythonVersion": None,
        "pythonExecutable": str(probe_config.python) if probe_config.python else None,
        "torchVersion": None,
        "torchNpuVersion": None,
        "startedAt": started_at,
        "finishedAt": None,
        "elapsedSeconds": 0.0,
        "lease": {
            "resource": lease_resource,
            "path": str(lease_path) if lease_path else None,
            "inode": lease_inode,
            "reusedForGate": reused_for_gate,
            "heldAcrossGate": held_across_gate,
        },
        "compute": {
            "npuAvailable": False,
            "deviceCount": 0,
            "tensorOnDevice": False,
            "vectorOk": False,
            "bf16GemmEnabled": bool(probe_config.bf16_gemm),
            "bf16GemmOk": None if not probe_config.bf16_gemm else False,
            "synchronizeOk": False,
            "deviceMemoryAllocated": 0,
            "numericalOk": False,
            "fp32MaxAbsError": None,
            "fp32MaxRelError": None,
            "bf16GemmMaxAbsError": None,
            "bf16GemmMaxRelError": None,
        },
        "exitCode": None,
        "timedOut": False,
        "unreaped": False,
        "wchan": None,
        "status": "BLOCKED_ENV",
        "failureClassification": None,
        "error": None,
        "cleanup": {
            "sigtermSent": False,
            "sigkillSent": False,
            "reaped": True,
            "survivingPids": [],
            "quarantineWritten": False,
            "quarantinePath": None,
        },
        "logs": {},
    }

    art_path = Path(artifacts_dir).resolve() if artifacts_dir is not None else None
    stdout_text = ""
    stderr_text = ""
    parsed_report: dict[str, Any] | None = None

    def _finalize() -> dict[str, Any]:
        result["finishedAt"] = now()
        result["elapsedSeconds"] = round(clock.monotonic() - started, 3)
        if art_path is not None:
            art_path.mkdir(parents=True, exist_ok=True, mode=0o700)
            out_ref = _write_file_and_ref(art_path / "stdout.log", stdout_text)
            err_ref = _write_file_and_ref(art_path / "stderr.log", stderr_text)
            rep_payload = parsed_report if parsed_report is not None else {
                "error": result.get("error"),
                "failureClassification": result.get("failureClassification"),
                "timedOut": result.get("timedOut"),
                "unreaped": result.get("unreaped"),
            }
            rep_ref = _write_file_and_ref(
                art_path / "probe_report.json",
                json.dumps(rep_payload, indent=2, sort_keys=True) + "\n",
            )
            result["logs"] = {
                "stdout": out_ref,
                "stderr": err_ref,
                "report": rep_ref,
            }
            res_file = art_path / "probe_result.json"
            res_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.chmod(res_file, 0o600)
        return result

    try:
        validate_probe_environment(probe_config)
    except ConfigError as exc:
        result["failureClassification"] = "probe_env_error"
        result["error"] = str(exc)
        stderr_text = str(exc) + "\n"
        return _finalize()

    timeout_sec = float(probe_config.timeout_seconds)
    if remaining_deadline is not None:
        if remaining_deadline <= 0:
            result["timedOut"] = True
            result["failureClassification"] = "active_probe_timeout"
            result["error"] = "remaining run-pool deadline exhausted before active probe started"
            return _finalize()
        timeout_sec = min(timeout_sec, float(remaining_deadline))

    script = _build_active_probe_bash(probe_config=probe_config, physical_device_id=physical_id)

    with tempfile.TemporaryDirectory(prefix="agent-gates-probe-") as tmpdir:
        tmp_root = Path(tmpdir)
        child_env = _clean_probe_env(tmp_root)
        try:
            proc = subprocess.Popen(
                ["/bin/bash", "-c", script],
                cwd=str(tmp_root),
                env=child_env,
                start_new_session=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            result["failureClassification"] = "probe_env_error"
            result["error"] = f"failed to launch active probe: {exc}"
            stderr_text = str(exc) + "\n"
            return _finalize()

        try:
            stdout_text, stderr_text = proc.communicate(timeout=max(0.1, timeout_sec))
            result["exitCode"] = proc.returncode
        except subprocess.TimeoutExpired:
            result["timedOut"] = True
            result["wchan"] = device_runtime.read_proc_wchan(proc.pid)
            sigterm_sent = False
            sigkill_sent = False
            reaped = False
            unreaped = False
            surviving: list[int] = []
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                sigterm_sent = True
            except (ProcessLookupError, PermissionError):
                pass
            try:
                out_tail, err_tail = proc.communicate(timeout=2.0)
                stdout_text = out_tail or ""
                stderr_text = err_tail or ""
                reaped = True
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    sigkill_sent = True
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    out_tail, err_tail = proc.communicate(timeout=1.0)
                    stdout_text = out_tail or ""
                    stderr_text = err_tail or ""
                    reaped = True
                except subprocess.TimeoutExpired:
                    unreaped = True
                    for stream in (proc.stdout, proc.stderr):
                        try:
                            if stream is not None:
                                stream.close()
                        except OSError:
                            pass
                    surviving = [proc.pid]

            q_record: dict[str, Any] = {}
            if unreaped and lease_path:
                q_record = device_runtime.quarantine_cleanup(
                    {
                        "pids": [proc.pid],
                        "sigterm": [proc.pid] if sigterm_sent else [],
                        "sigkill": [proc.pid] if sigkill_sent else [],
                        "surviving": surviving,
                        "seconds": round(clock.monotonic() - started, 3),
                    },
                    lease_path=str(lease_path),
                    resource=lease_resource,
                    device=physical_id,
                    token="active-probe",
                    phase="active_probe",
                    reason=f"active probe timed out after {timeout_sec}s and could not be reaped",
                )
                device_runtime.retire_stuck_probe(proc.pid)

            result["exitCode"] = proc.returncode
            result["unreaped"] = unreaped
            result["failureClassification"] = "active_probe_timeout"
            result["error"] = (
                f"active device probe timed out after {round(clock.monotonic() - started, 3)}s "
                f"on physical device {physical_id}"
            )
            result["cleanup"] = {
                "sigtermSent": sigterm_sent,
                "sigkillSent": sigkill_sent,
                "reaped": reaped,
                "survivingPids": surviving,
                "quarantineWritten": bool(q_record.get("written")),
                "quarantinePath": q_record.get("path"),
            }
            return _finalize()

    for line in reversed((stdout_text or "").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            candidate = json.loads(line)
            if isinstance(candidate, dict) and "compute" in candidate:
                parsed_report = candidate
                break
        except ValueError:
            continue

    if parsed_report is not None:
        for key in ("cannVersion", "pythonVersion", "pythonExecutable", "torchVersion", "torchNpuVersion"):
            if parsed_report.get(key) is not None:
                result[key] = parsed_report[key]
        if isinstance(parsed_report.get("compute"), dict):
            result["compute"] = parsed_report["compute"]
        if result["exitCode"] == 0 and result["compute"].get("numericalOk") and result["compute"].get("npuAvailable"):
            result["status"] = "PASS"
            result["failureClassification"] = None
            result["error"] = None
        else:
            result["status"] = "BLOCKED_ENV"
            result["failureClassification"] = (
                parsed_report.get("failureClassification")
                or ("probe_env_error" if result["exitCode"] == 3 else "device_error")
            )
            result["error"] = parsed_report.get("error") or (
                (stderr_text or stdout_text or f"active probe exited {result['exitCode']}").strip()[-500:]
            )
    else:
        result["status"] = "BLOCKED_ENV"
        result["failureClassification"] = "probe_env_error"
        tail = (stderr_text or stdout_text or f"active probe exited {result['exitCode']} without JSON report").strip()
        result["error"] = tail[-500:]

    return _finalize()


def probe_devices(
    *,
    config: Config,
    workspace_id: str,
    adapter_id: str | None = None,
    device_pool: list[str] | tuple[str, ...] | None = None,
    active: bool = False,
    timeout: float | None = None,
    device_lock_root: Path | None = None,
) -> dict[str, Any]:
    """Execute L0 passive (and optional L1 active) probes across authorized workspace devices."""
    if timeout is not None and (type(timeout) is bool or timeout <= 0):
        raise api.APIError(
            api.ErrorCode.INVALID_REQUEST,
            "timeout must be a positive number",
            field="timeout",
        )
    try:
        ws = config.workspace(workspace_id)
    except ConfigError as exc:
        raise api.APIError(api.ErrorCode.UNKNOWN_WORKSPACE, str(exc), field=exc.field) from None

    resolved_adapter = adapter_id
    if resolved_adapter is None:
        if len(ws.adapters) == 1:
            resolved_adapter = ws.adapters[0]
        else:
            npu_adapters = [aid for aid in ws.adapters if is_device_adapter(aid)]
            if len(npu_adapters) == 1:
                resolved_adapter = npu_adapters[0]
    if resolved_adapter is not None:
        if resolved_adapter not in ws.adapters:
            raise api.APIError(
                api.ErrorCode.ADAPTER_NOT_ALLOWED,
                f"adapter {resolved_adapter!r} is not registered for workspace {workspace_id!r}",
            )
        config.adapter(resolved_adapter)

    probe_config = config.effective_probe(resolved_adapter)
    if active:
        if not probe_config.enabled:
            prefix = f"adapters.{resolved_adapter}.probe" if resolved_adapter else "devices.probe"
            raise ConfigError(
                f"{prefix}.enabled",
                "active device probe is disabled; enable [probe] before running --active",
            )
        validate_probe_environment(
            probe_config,
            field_prefix=f"adapters.{resolved_adapter}.probe" if resolved_adapter else "devices.probe",
        )
        if timeout is not None:
            probe_config = ProbeConfig(
                enabled=probe_config.enabled,
                probe_type=probe_config.probe_type,
                cann_setup=probe_config.cann_setup,
                conda_sh=probe_config.conda_sh,
                conda_env=probe_config.conda_env,
                python=probe_config.python,
                timeout_seconds=float(timeout),
                bf16_gemm=probe_config.bf16_gemm,
            )

    global_allowed = config.devices.allowed
    ws_allowed = (
        {str(d) for d in ws.allowed_npu_devices} if ws.allowed_npu_devices is not None else None
    )
    if global_allowed is not None and ws_allowed is not None:
        effective_allowed: set[str] | None = set(global_allowed) & ws_allowed
    elif ws_allowed is not None:
        effective_allowed = set(ws_allowed)
    elif global_allowed is not None:
        effective_allowed = set(global_allowed)
    else:
        effective_allowed = None

    candidates: list[str] = []
    if device_pool is not None:
        if len(device_pool) == 0:
            raise api.APIError(
                api.ErrorCode.INVALID_REQUEST,
                "device_pool must not be empty",
                field="device_pool",
            )
        for raw in device_pool:
            s = str(raw).strip()
            if not re.fullmatch(r"[0-9]+", s):
                raise api.APIError(
                    api.ErrorCode.INVALID_REQUEST,
                    "device_id must be a nonnegative decimal ID",
                    field="device_pool",
                )
            norm = str(int(s))
            if not config.devices.permits(norm):
                raise api.APIError(
                    api.ErrorCode.DEVICE_NOT_AUTHORIZED,
                    f"device {norm} is excluded by devices.allowed_npu_devices",
                    field="devices.allowed_npu_devices",
                    details={"allowed": sorted(config.devices.allowed or [])},
                )
            if not ws.permits_device(norm):
                raise api.APIError(
                    api.ErrorCode.DEVICE_NOT_AUTHORIZED,
                    f"device {norm} is excluded by workspaces.{ws.id}.allowed_npu_devices",
                    field=f"workspaces.{ws.id}.allowed_npu_devices",
                    details={"allowed": [str(d) for d in ws.allowed_npu_devices or ()]},
                )
            if norm not in candidates:
                candidates.append(norm)
    else:
        if ws.default_npu_device is not None:
            d_str = str(ws.default_npu_device)
            if config.devices.permits(d_str) and ws.permits_device(d_str):
                candidates.append(d_str)
        if ws.allowed_npu_devices is not None:
            for d in ws.allowed_npu_devices:
                s = str(d)
                if (effective_allowed is None or s in effective_allowed) and s not in candidates:
                    candidates.append(s)
        elif effective_allowed is not None:
            if config.devices.default_device is not None and config.devices.default_device in effective_allowed:
                if config.devices.default_device not in candidates:
                    candidates.append(config.devices.default_device)
            for s in sorted(effective_allowed, key=int):
                if s not in candidates:
                    candidates.append(s)
        elif config.devices.default_device is not None:
            candidates.append(config.devices.default_device)
        else:
            candidates.append("0")

    if not candidates:
        raise api.APIError(
            api.ErrorCode.DEVICE_NOT_AUTHORIZED,
            f"no authorized NPU devices configured for workspace {workspace_id!r}",
        )

    dev_lock_dir = device_lock_root or config.devices.device_lock_root or locking.device_lock_root()
    l0_timeout = float(timeout) if timeout is not None else 5.0
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="agent-gates-probe-cli-") as tmpdir:
        for dev in candidates:
            l0 = run_passive_probe(
                dev,
                config=config,
                workspace_id=workspace_id,
                device_lock_root=dev_lock_dir,
                timeout=l0_timeout,
                allow_alarm_for_active=bool(active),
            )
            entry: dict[str, Any] = {
                "deviceId": dev,
                "status": l0["status"],
                "passiveProbe": l0,
                "activeDeviceProbe": None,
                "classification": l0["classification"],
                "error": l0["error"],
            }
            if active and l0["ok"]:
                try:
                    with locking.ResourceLock(f"npu:{dev}", root=dev_lock_dir, timeout=0.0) as lock:
                        l1 = run_active_probe(
                            dev,
                            probe_config=probe_config,
                            lease_info={
                                "resource": lock.resource,
                                "path": str(lock.path),
                                "reusedForGate": False,
                                "heldAcrossGate": False,
                            },
                            remaining_deadline=probe_config.timeout_seconds,
                            artifacts_dir=Path(tmpdir) / f"dev-{dev}",
                            device_model=l0.get("deviceModel"),
                            config=config,
                        )
                    entry["activeDeviceProbe"] = l1
                    entry["status"] = l1["status"]
                    entry["classification"] = l1.get("failureClassification") or ("pass" if l1["status"] == "PASS" else "device_error")
                    entry["error"] = l1.get("error")
                except locking.LockBusy as exc:
                    entry["status"] = "BLOCKED_ENV"
                    entry["classification"] = "device_lease_busy"
                    entry["error"] = str(exc)
            results.append(entry)

    available = [item["deviceId"] for item in results if item["status"] == "PASS"]
    if all(item["status"] == "PASS" for item in results):
        overall = "PASS"
    elif any(item["status"] == "FAIL" for item in results):
        overall = "FAIL"
    else:
        overall = "BLOCKED_ENV"

    return {
        "status": overall,
        "mode": "active" if active else "passive",
        "workspace": workspace_id,
        "adapter": resolved_adapter,
        "candidatePool": candidates,
        "availableDevices": available,
        "devices": results,
    }
