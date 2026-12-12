"""Thin V2 auto-failover controller over bounded authorized NPU devices.

This controller composes V2 ``ExecutionManager.submit``, ``wait``, ``cancel``,
``EvidenceStore.read``, and optional ``verify_requirements`` without adding a
parallel execution backend or receipt store. Each device attempt creates an
independent ``execution_id``, ``run_id``, and ``receipt.json`` bound to a
single physical device.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import re
import signal
import tempfile
import threading
import time

from . import api_types as api
from . import locking
from .machine_env import is_device_adapter
from .config import ConfigError
from .device_probe import run_active_probe, run_passive_probe, validate_probe_environment
from .docker_quarantine import QUARANTINED_GATES
from .execution import ExecutionManager, _terminal
from .manifest import ManifestError
from .source_identity import snapshot
from .verify_requirements import verify_requirements

CONFIRMED_DEVICE_INFRA_CAUSES = frozenset({
    "device_lease_busy",
    "device_quarantined",
    "device_missing",
    "device_error",
    "external_occupancy",
    "occupancy_unknown",
    "probe_unavailable",
    "busy_device_not_responding",
    "device_unavailable",
    "device_resource_rejected",
})

_RETRYABLE_TIMEOUT_CAUSES = frozenset({
    "active_probe_timeout",
})

_NON_RETRYABLE_PROBE_CLASSIFICATIONS = frozenset({
    "device_probe_unattributed",
    "device_probe_timeout",
    "device_probe_failed",
    "device_probe_empty_output",
    "probe_env_error",
    "non_device_host_tool_missing",
})

_SHARED_ENV_CLASSIFICATIONS = frozenset({
    "probe_unavailable",
    "active_probe_timeout",
    "probe_env_error",
    "shared_software_env_error",
})

_DEVICE_RESOURCE_HINTS = (
    "device",
    "npu",
    "card",
    "lease",
    "quarantine",
    "occupancy",
    "hbm",
    "smi",
    "driver",
)

_NON_DEVICE_ONLY_HINTS = (
    "disk",
    "conda",
    "venv",
    "pip",
    "no space left on device",
    "cann",
    "toolchain",
    "ptoas",
    "cmake",
    "torch_npu",
    "python",
    "modulenotfound",
    "importerror",
    "version mismatch",
    "probe_env_error",
)

_DEVICE_RESOURCE_BUSY_RE = re.compile(r"\bresource[_ ]busy:\s*npu:[0-9]+\b")
_NON_DEVICE_HINT_RE = re.compile(
    r"(?:\bdisk\b|\bconda\b|\bvenv\b|\bpip\b|\bno space left on device\b"
    r"|\bcann(?:[-_0-9.]+)?\b|\btoolchain\b|\bptoas\b|\bcmake\b"
    r"|\btorch_npu\b|\bpython[0-9.]*\b|\bmodulenotfound(?:error)?\b"
    r"|\bimporterror\b|\bversion mismatch\b|\bprobe_env_error\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FailoverDecision:
    retryable: bool
    classification: str
    reason: str
    gate_status: str | None = None


def _has_non_device_hint(detail: str) -> bool:
    return bool(_NON_DEVICE_HINT_RE.search(detail))


def _is_device_resource_detail(detail: str) -> bool:
    lower = detail.lower()
    if _has_non_device_hint(lower):
        return False
    if any(hint in lower for hint in _DEVICE_RESOURCE_HINTS):
        return True
    return False


def _has_explicit_numerical_failure(obs: dict) -> bool:
    if not isinstance(obs, dict):
        return False
    if obs.get("numericalFailurePreserved") is True:
        return True
    if obs.get("numericalOk") is False:
        return True
    tests_failed = obs.get("testsFailed")
    if type(tests_failed) is int and tests_failed > 0:
        return True
    return False


def _normalize_shared_env_reason(reason: str) -> str:
    lower = " ".join(str(reason or "").lower().split())
    lower = re.sub(r"\bnpu:[0-9]+\b", "npu:<dev>", lower)
    lower = re.sub(r"\b(?:device|card|npu)\s+[0-9]+\b", "device <dev>", lower)
    lower = re.sub(r"\b[0-9a-f]{16,}\b", "<id>", lower)
    return lower


def _is_shared_software_env_failure(classification: str, reason: str) -> bool:
    if classification in _SHARED_ENV_CLASSIFICATIONS:
        return True
    lower = str(reason or "").lower()
    return _has_non_device_hint(lower) or any(
        tok in lower
        for tok in ("npu-smi", "smi ", "set_env.sh", "ascend_home", "shared library")
    )


def _cause_from_detail(detail: str, default: str) -> str:
    lower = detail.lower()
    for cause in CONFIRMED_DEVICE_INFRA_CAUSES:
        if cause in lower:
            return cause
    return default


def _classify_blocked_gate(gate: dict) -> tuple[bool, str, str]:
    failures = [str(item) for item in (gate.get("failures") or [])]
    obs = gate.get("observations") if isinstance(gate.get("observations"), dict) else {}
    window = gate.get("deviceWindow") if isinstance(gate.get("deviceWindow"), dict) else {}
    cfg_obs = gate.get("configObservation") if isinstance(gate.get("configObservation"), dict) else None
    cfg_reason = str(gate.get("configReason") or "")

    if _has_explicit_numerical_failure(obs):
        return False, "fail", str(obs.get("error") or cfg_reason or "explicit numerical failure")

    if "DEPENDENCY_NOT_PASSED" in failures:
        return False, "dependency_not_passed", "DEPENDENCY_NOT_PASSED"
    if "CONFIG_CHECK_MISSING" in failures:
        return False, "config_check_missing", "CONFIG_CHECK_MISSING"
    if any("quarantined" in item.lower() for item in failures):
        return False, "quarantined_recipe", "; ".join(failures)

    for item in failures:
        if _DEVICE_RESOURCE_BUSY_RE.search(item.lower()):
            return True, "device_lease_busy", item

    if "CONFIG_CHECK_FAILED" in failures:
        if cfg_obs is not None:
            category = str(cfg_obs.get("category") or "")
            detail = str(cfg_obs.get("detail") or "")
            if category == "DEVICE":
                if _has_non_device_hint(detail) or "smi tool not found" in detail.lower():
                    return False, "non_device_config_error", detail or cfg_reason or "DEVICE"
                cause = _cause_from_detail(detail, "device_unavailable")
                return True, cause, detail or cfg_reason or cause
            if category == "RESOURCE":
                if _is_device_resource_detail(detail) and "smi tool not found" not in detail.lower():
                    cause = _cause_from_detail(detail, "device_resource_rejected")
                    return True, cause, detail or cfg_reason or cause
                return False, "non_device_resource_error", detail or cfg_reason or "RESOURCE"
            return (
                False,
                f"non_device_config_{category.lower()}" if category else "non_device_config",
                detail or cfg_reason or "CONFIG_CHECK_FAILED",
            )
        return False, "unconfirmed_config_check_failed", cfg_reason or "CONFIG_CHECK_FAILED"

    health = obs.get("healthMonitoring") if isinstance(obs.get("healthMonitoring"), dict) else {}
    abort = health.get("abort") if isinstance(health.get("abort"), dict) else {}
    abort_kind = str(abort.get("kind") or "").strip().lower()
    if abort_kind in CONFIRMED_DEVICE_INFRA_CAUSES or abort_kind in _RETRYABLE_TIMEOUT_CAUSES:
        return True, abort_kind, str(abort.get("reason") or obs.get("error") or abort_kind)

    probe_obs = obs.get("deviceProbe") if isinstance(obs.get("deviceProbe"), dict) else {}
    active_probe_obs = (
        gate.get("activeDeviceProbe")
        if isinstance(gate.get("activeDeviceProbe"), dict)
        else (obs.get("activeDeviceProbe") if isinstance(obs.get("activeDeviceProbe"), dict) else {})
    )
    err_text = str(obs.get("error") or active_probe_obs.get("error") or cfg_reason or "")
    for raw_cause in (
        active_probe_obs.get("failureClassification"),
        obs.get("deviceInfraCause"),
        obs.get("failoverCause"),
        obs.get("classification"),
        probe_obs.get("classification"),
    ):
        if raw_cause is None:
            continue
        norm = str(raw_cause).strip().lower()
        if norm in _NON_RETRYABLE_PROBE_CLASSIFICATIONS:
            return False, norm, err_text or norm
        if norm in _RETRYABLE_TIMEOUT_CAUSES:
            if _has_non_device_hint(err_text):
                return False, "probe_env_error", err_text or norm
            return True, norm, err_text or norm
        if norm in CONFIRMED_DEVICE_INFRA_CAUSES:
            if _has_non_device_hint(err_text) or "smi tool not found" in err_text.lower():
                return False, "non_device_config_error", err_text or norm
            return True, norm, err_text or norm

    if obs.get("deviceOccupancy") == "quarantined" or window.get("occupancy") == "quarantined":
        return True, "device_quarantined", str(obs.get("error") or cfg_reason or "device quarantined")

    err_cat = str(obs.get("errorCategory") or "").strip().lower()
    if err_cat == "occupancy":
        occ = str(obs.get("deviceOccupancy") or window.get("occupancy") or "").strip().lower()
        err_msg = str(obs.get("error") or cfg_reason or "").lower()
        if occ == "quarantined":
            cause = "device_quarantined"
        elif occ.startswith("shared("):
            cause = "external_occupancy"
        elif window.get("notOpened") is True or "did not open" in err_msg or "lease" in err_msg:
            cause = "device_lease_busy"
        else:
            cause = "occupancy_unknown"
        return True, cause, str(obs.get("error") or cfg_reason or cause)

    if err_cat == "infra":
        err_msg = str(obs.get("error") or cfg_reason or "").lower()
        if (
            not _has_non_device_hint(err_msg)
            and "smi tool not found" not in err_msg
            and (
                obs.get("deviceOccupancy") == "quarantined"
                or health.get("outcome") in {"deadline_unreclaimable", "cleanup_incomplete"}
                or any(tok in err_msg for tok in ("quarantine", "device", "npu", "lease", "reap"))
            )
        ):
            return True, "device_unavailable", str(obs.get("error") or cfg_reason or "device infra failure")

    # Never fail over on bare exit code 75 or unstructured BLOCKED_ENV.
    return False, "unconfirmed_blocked_env", cfg_reason or "; ".join(failures) or "unconfirmed BLOCKED_ENV"


def classify_failover_eligibility(
    status: api.ExecutionStatus,
    receipt: dict | None = None,
) -> FailoverDecision:
    """Decide whether one terminal attempt is eligible for device failover."""
    if status.state is api.ExecutionState.CANCELLED:
        return FailoverDecision(
            False, "cancelled", status.exit_reason or "execution cancelled"
        )
    if status.state is api.ExecutionState.INTERRUPTED:
        exit_reason = status.exit_reason or ""
        if exit_reason.startswith("REQUEST_IDENTITY_CHANGED:") and "SOURCE_IDENTITY_CHANGED" in exit_reason:
            return FailoverDecision(
                False,
                "source_identity_changed",
                exit_reason,
                gate_status="STALE",
            )
        return FailoverDecision(
            False, "interrupted", exit_reason or "execution interrupted"
        )
    if status.state is not api.ExecutionState.FINISHED:
        return FailoverDecision(
            False,
            f"non_terminal_{status.state.value.lower()}",
            status.exit_reason or status.state.value,
        )

    if receipt is None:
        exit_reason = status.exit_reason or ""
        if exit_reason.startswith("RESOURCE_BUSY:"):
            lower = exit_reason.lower()
            if _DEVICE_RESOURCE_BUSY_RE.search(lower):
                return FailoverDecision(True, "device_lease_busy", exit_reason)
            return FailoverDecision(False, "non_device_resource_busy", exit_reason)
        return FailoverDecision(
            False,
            "missing_receipt",
            exit_reason or "execution finished without a receipt",
        )

    receipt_status = receipt.get("status")
    if receipt_status == "PASS":
        return FailoverDecision(False, "pass", "passed", gate_status="PASS")

    gates = [g for g in receipt.get("gates", []) if isinstance(g, dict)]
    if receipt_status != "BLOCKED_ENV":
        failures = [
            f"{g.get('gateId')}:{','.join(str(x) for x in (g.get('failures') or []))}"
            for g in gates
            if g.get("status") != "PASS"
        ]
        reason = "; ".join(failures) or f"receipt status {receipt_status}"
        return FailoverDecision(
            False,
            str(receipt_status or "unknown").lower(),
            reason,
            gate_status=receipt_status,
        )

    for gate in gates:
        if gate.get("status") in {"FAIL", "STALE", "INVALID_EVIDENCE"}:
            return FailoverDecision(
                False,
                str(gate.get("status")).lower(),
                f"gate {gate.get('gateId')} reported {gate.get('status')}",
                gate_status=receipt_status,
            )
        if _has_explicit_numerical_failure(gate.get("observations") or {}):
            return FailoverDecision(
                False,
                "fail",
                f"gate {gate.get('gateId')} recorded explicit numerical/test failure",
                gate_status="FAIL",
            )

    blocked = [g for g in gates if g.get("status") == "BLOCKED_ENV"]
    if not blocked:
        return FailoverDecision(
            False,
            "unconfirmed_blocked_env",
            "BLOCKED_ENV receipt contained no blocked gate",
            gate_status="BLOCKED_ENV",
        )

    decisions = [_classify_blocked_gate(gate) for gate in blocked]
    for retryable, classification, reason in decisions:
        if not retryable:
            return FailoverDecision(
                False, classification, reason, gate_status="BLOCKED_ENV"
            )

    first_class, first_reason = decisions[0][1], decisions[0][2]
    return FailoverDecision(
        True,
        first_class,
        "; ".join(item[2] for item in decisions if item[2]) or first_reason,
        gate_status="BLOCKED_ENV",
    )


def expand_adapter_gates(
    manager: ExecutionManager,
    workspace_id: str,
    adapter_id: str,
) -> list[str]:
    """Expand all permitted non-quarantined gates of an adapter for a workspace."""
    try:
        workspace = manager.config.workspace(workspace_id)
    except ConfigError as exc:
        raise api.APIError(
            api.ErrorCode.UNKNOWN_WORKSPACE, str(exc), field=exc.field
        ) from None
    try:
        manifest = manager.registry.get(adapter_id)
    except (ManifestError, OSError, ValueError) as exc:
        raise api.APIError(api.ErrorCode.UNKNOWN_ADAPTER, str(exc)) from None
    if adapter_id not in workspace.adapters:
        raise api.APIError(
            api.ErrorCode.ADAPTER_NOT_ALLOWED,
            "adapter " + repr(adapter_id) + " is not registered for workspace " + repr(workspace_id),
            details={"registered": list(workspace.adapters)},
        )
    all_gates = list(manifest.gates)
    quarantined = QUARANTINED_GATES.get(adapter_id, ())
    selected = [g for g in all_gates if g not in quarantined]
    if not selected:
        selected = all_gates
    if workspace.allowed_gates is not None:
        filtered = [g for g in selected if g in workspace.allowed_gates]
        if filtered:
            selected = filtered
    return selected


def resolve_device_pool(
    manager: ExecutionManager,
    workspace_id: str,
    adapter_id: str,
    gates: list[str],
    device_pool: list[str] | tuple[str, ...] | None = None,
    *,
    target: str | None = None,
    candidate: str | None = None,
    source: str | None = None,
) -> tuple[bool, list[str | None]]:
    """Validate request and resolve bounded authorized candidate device pool."""
    workspace, manifest, ordered, _binding, effective_source = manager._resolve(
        workspace_id, adapter_id, list(gates), target, candidate, source=source
    )
    needs_device = is_device_adapter(adapter_id) and any(
        manifest.resolve_recipe(manifest.gates[gate_id]["recipeId"], effective_source).uses_device
        for gate_id in ordered
    )

    if device_pool is not None:
        if len(device_pool) == 0:
            raise api.APIError(
                api.ErrorCode.INVALID_REQUEST,
                "device_pool must not be empty",
                field="device_pool",
            )
        candidates: list[str | None] = []
        for raw_dev in device_pool:
            resolved = manager._device_for(workspace_id, adapter_id, raw_dev)
            if resolved not in candidates:
                candidates.append(resolved)
        if not needs_device:
            return False, [None]
        return True, candidates

    if not needs_device:
        return False, [None]

    default = manager._device_for(workspace_id, adapter_id, None)
    _ws, effective_allowed = manager._effective_allowed_devices(workspace_id)
    ordered_pool: list[str] = []
    if default is not None:
        ordered_pool.append(default)
    if workspace.allowed_npu_devices is not None:
        for dev in workspace.allowed_npu_devices:
            s = str(dev)
            if (effective_allowed is None or s in effective_allowed) and s not in ordered_pool:
                ordered_pool.append(s)
    elif effective_allowed is not None:
        for s in sorted(effective_allowed, key=int):
            if s not in ordered_pool:
                ordered_pool.append(s)
    return True, list(ordered_pool)


def parse_device_pool_arg(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise api.APIError(
            api.ErrorCode.INVALID_REQUEST,
            "device pool must contain at least one device id",
            field="device_pool",
        )
    return parts


def run_pool(
    manager: ExecutionManager,
    *,
    workspace: str,
    adapter: str,
    gates: list[str] | None = None,
    all_gates: bool = False,
    device_pool: list[str] | tuple[str, ...] | None = None,
    deadline_seconds: float = 1800.0,
    poll_interval: float = 1.0,
    request_id_prefix: str | None = None,
    target: str | None = None,
    candidate: str | None = None,
    source: str | None = None,
    verify: bool = False,
    device_lock_root=None,
    passive_probe_fn=None,
    active_probe_fn=None,
    time_mod=None,
) -> dict:
    """Execute one request across a finite authorized device pool with bounded failover."""
    clock = time_mod or time
    if (
        type(deadline_seconds) is bool
        or not isinstance(deadline_seconds, (int, float))
        or not math.isfinite(float(deadline_seconds))
        or deadline_seconds <= 0
    ):
        raise api.APIError(
            api.ErrorCode.INVALID_REQUEST,
            "deadline_seconds must be a finite positive number",
            field="deadline_seconds",
        )
    if (
        type(poll_interval) is bool
        or not isinstance(poll_interval, (int, float))
        or not math.isfinite(float(poll_interval))
        or poll_interval <= 0
    ):
        raise api.APIError(
            api.ErrorCode.INVALID_REQUEST,
            "poll_interval must be a finite positive number",
            field="poll_interval",
        )

    if all_gates:
        if gates:
            raise api.APIError(
                api.ErrorCode.INVALID_REQUEST,
                "cannot pass both gates and all_gates=True",
                field="gates",
            )
        selected_gates = expand_adapter_gates(manager, workspace, adapter)
    else:
        selected_gates = list(gates or [])

    _needs_device, candidates = resolve_device_pool(
        manager,
        workspace,
        adapter,
        selected_gates,
        device_pool,
        target=target,
        candidate=candidate,
        source=source,
    )
    probe_cfg = (
        manager.config.effective_probe(adapter)
        if hasattr(manager.config, "effective_probe")
        else None
    )
    if _needs_device and probe_cfg is not None and probe_cfg.enabled:
        try:
            validate_probe_environment(probe_cfg, field_prefix=f"adapters.{adapter}.probe")
        except ConfigError as exc:
            raise api.APIError(
                api.ErrorCode.CONFIG_INVALID,
                str(exc),
                field=exc.field,
            ) from None

    ws_entry = manager.config.workspace(workspace)
    effective_source = manager._resolve_source(ws_entry, source)
    try:
        initial_source = snapshot(effective_source)
    except (OSError, ValueError) as exc:
        raise api.APIError(
            api.ErrorCode.INVALID_REQUEST,
            "workspace source cannot be snapshotted: " + str(exc),
            field="source",
        ) from None

    deadline = clock.monotonic() + float(deadline_seconds)
    attempts: list[dict] = []
    seen_shared_env_errors: set[tuple[str, str]] = set()
    deadline_exceeded = False
    active_execution_id: str | None = None
    active_device: str | None = None
    active_index: int = 0

    def _stale_source_result(reason: str) -> dict:
        last = attempts[-1] if attempts else {}
        return {
            "status": "STALE",
            "workspace": workspace,
            "adapter": adapter,
            "gates": list(selected_gates),
            "source": str(effective_source),
            "selectedDeviceId": None,
            "executionId": last.get("executionId"),
            "runId": last.get("runId"),
            "receiptPath": last.get("receiptPath"),
            "candidatePool": [c for c in candidates if c is not None],
            "attempts": attempts,
            "exhausted": False,
            "deadlineExceeded": False,
            "classification": "source_identity_changed",
            "reason": reason,
        }

    on_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = None
    if on_main_thread:
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(signum, frame):
            raise KeyboardInterrupt("run-pool cancelled by SIGTERM")

        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        for index, device_id in enumerate(candidates):
            active_index = index
            active_device = device_id
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                deadline_exceeded = True
                break

            try:
                current_source = snapshot(effective_source)
            except (OSError, ValueError) as exc:
                return _stale_source_result("SOURCE_IDENTITY_CHANGED: " + str(exc))
            if current_source != initial_source:
                return _stale_source_result(
                    "SOURCE_IDENTITY_CHANGED: source modified between failover attempts"
                )

            l0_result = None
            if (
                _needs_device
                and device_id is not None
                and probe_cfg is not None
                and probe_cfg.enabled
            ):
                l0_runner = passive_probe_fn or run_passive_probe
                l0_kwargs = {
                    "config": manager.config,
                    "workspace_id": workspace,
                    "device_lock_root": device_lock_root,
                    "timeout": min(5.0, max(0.5, remaining)),
                }
                if "allow_alarm_for_active" in inspect.signature(l0_runner).parameters:
                    l0_kwargs["allow_alarm_for_active"] = bool(
                        probe_cfg is not None and probe_cfg.enabled
                    )
                l0_result = l0_runner(device_id, **l0_kwargs)
                if not l0_result.get("ok"):
                    l0_class = str(l0_result.get("classification") or "device_unavailable")
                    l0_reason = str(l0_result.get("error") or "L0 passive probe failed")
                    l0_retryable = bool(l0_result.get("retryable", True))
                    attempt_record = {
                        "attemptIndex": index,
                        "executionId": None,
                        "runId": None,
                        "deviceId": device_id,
                        "state": "BLOCKED_ENV",
                        "gateStatus": "BLOCKED_ENV",
                        "receiptPath": None,
                        "retryable": l0_retryable,
                        "classification": l0_class,
                        "reason": l0_reason,
                        "passiveProbe": l0_result,
                    }
                    attempts.append(attempt_record)
                    if not l0_retryable:
                        return {
                            "status": "BLOCKED_ENV",
                            "workspace": workspace,
                            "adapter": adapter,
                            "gates": list(selected_gates),
                            "source": str(effective_source),
                            "selectedDeviceId": None,
                            "executionId": None,
                            "runId": None,
                            "receiptPath": None,
                            "candidatePool": [c for c in candidates if c is not None],
                            "attempts": attempts,
                            "exhausted": False,
                            "deadlineExceeded": False,
                            "reason": l0_reason,
                        }
                    if _is_shared_software_env_failure(l0_class, l0_reason):
                        shared_key = (l0_class, _normalize_shared_env_reason(l0_reason))
                        if shared_key in seen_shared_env_errors:
                            return {
                                "status": "BLOCKED_ENV",
                                "workspace": workspace,
                                "adapter": adapter,
                                "gates": list(selected_gates),
                                "source": str(effective_source),
                                "selectedDeviceId": None,
                                "executionId": None,
                                "runId": None,
                                "receiptPath": None,
                                "candidatePool": [c for c in candidates if c is not None],
                                "attempts": attempts,
                                "exhausted": False,
                                "deadlineExceeded": False,
                                "sharedEnvErrorRepeated": True,
                                "reason": (
                                    f"identical shared software/environment error repeated across cards "
                                    f"({l0_class}): {l0_reason}"
                                ),
                            }
                        seen_shared_env_errors.add(shared_key)
                    continue

                if l0_result.get("requiresActiveProbe"):
                    dev_lock_dir = (
                        device_lock_root
                        or manager.config.devices.device_lock_root
                        or locking.device_lock_root()
                    )
                    l1_runner = active_probe_fn or run_active_probe
                    try:
                        with locking.ResourceLock(f"npu:{device_id}", root=dev_lock_dir, timeout=0.0) as lock, \
                             tempfile.TemporaryDirectory(prefix="agent-gates-failover-probe-") as probe_tmp:
                            l1_res = l1_runner(
                                device_id,
                                probe_config=probe_cfg,
                                lease_info={
                                    "resource": lock.resource,
                                    "path": str(lock.path),
                                    "reusedForGate": False,
                                    "heldAcrossGate": False,
                                },
                                remaining_deadline=remaining,
                                artifacts_dir=Path(probe_tmp),
                                device_model=l0_result.get("deviceModel"),
                                config=manager.config,
                            )
                    except locking.LockBusy as exc:
                        attempts.append({
                            "attemptIndex": index,
                            "executionId": None,
                            "runId": None,
                            "deviceId": device_id,
                            "state": "BLOCKED_ENV",
                            "gateStatus": "BLOCKED_ENV",
                            "receiptPath": None,
                            "retryable": True,
                            "classification": "device_lease_busy",
                            "reason": str(exc),
                            "passiveProbe": l0_result,
                        })
                        continue

                    if l1_res.get("status") != "PASS":
                        l1_class = str(l1_res.get("failureClassification") or "device_error")
                        l1_reason = str(l1_res.get("error") or "active compute probe failed on Alarm card")
                        attempts.append({
                            "attemptIndex": index,
                            "executionId": None,
                            "runId": None,
                            "deviceId": device_id,
                            "state": "BLOCKED_ENV",
                            "gateStatus": "BLOCKED_ENV",
                            "receiptPath": None,
                            "retryable": True,
                            "classification": l1_class,
                            "reason": l1_reason,
                            "passiveProbe": l0_result,
                            "activeDeviceProbe": l1_res,
                        })
                        if _is_shared_software_env_failure(l1_class, l1_reason):
                            shared_key = (l1_class, _normalize_shared_env_reason(l1_reason))
                            if shared_key in seen_shared_env_errors:
                                return {
                                    "status": "BLOCKED_ENV",
                                    "workspace": workspace,
                                    "adapter": adapter,
                                    "gates": list(selected_gates),
                                    "source": str(effective_source),
                                    "selectedDeviceId": None,
                                    "executionId": None,
                                    "runId": None,
                                    "receiptPath": None,
                                    "candidatePool": [c for c in candidates if c is not None],
                                    "attempts": attempts,
                                    "exhausted": False,
                                    "deadlineExceeded": False,
                                    "sharedEnvErrorRepeated": True,
                                    "reason": (
                                        f"identical shared software/environment error repeated across cards "
                                        f"({l1_class}): {l1_reason}"
                                    ),
                                }
                            seen_shared_env_errors.add(shared_key)
                        continue

                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    deadline_exceeded = True
                    break

            req_id = None
            if request_id_prefix:
                req_id = f"{request_id_prefix}-{index}-{device_id if device_id is not None else 'none'}"

            submit_deadline_epoch = (
                time.time() + float(remaining)
                if _needs_device and probe_cfg is not None and probe_cfg.enabled
                else None
            )
            try:
                status = manager.submit(
                    api.ExecutionRequest(
                        workspace=workspace,
                        adapter=adapter,
                        gates=list(selected_gates),
                        request_id=req_id,
                        target=target,
                        candidate=candidate,
                        device_id=device_id,
                        source=source,
                        expected_source_identity=initial_source,
                    ),
                    deadline_epoch=submit_deadline_epoch,
                )
            except api.APIError as exc:
                if exc.code is api.ErrorCode.RECEIPT_STALE:
                    return _stale_source_result(exc.message)
                raise

            active_execution_id = status.execution_id

            while not _terminal(status.state.value):
                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    deadline_exceeded = True
                    status = manager.cancel(status.execution_id)
                    break
                wait_step = min(float(poll_interval), remaining, 60.0)
                status = manager.wait(status.execution_id, timeout=wait_step).status

            active_execution_id = None

            receipt = None
            receipt_path = None
            if status.run_id is not None:
                try:
                    receipt = manager.evidence.read(status.run_id)
                    receipt_path = str(manager.evidence.directory(status.run_id) / "receipt.json")
                except (OSError, ValueError):
                    receipt = None

            decision = classify_failover_eligibility(status, receipt)
            attempt_device = status.device_id if status.device_id is not None else device_id
            attempt_record = {
                "attemptIndex": index,
                "executionId": status.execution_id,
                "runId": status.run_id,
                "deviceId": attempt_device,
                "state": status.state.value,
                "gateStatus": decision.gate_status,
                "receiptPath": receipt_path,
                "retryable": decision.retryable,
                "classification": decision.classification,
                "reason": decision.reason,
            }
            if l0_result is not None:
                attempt_record["passiveProbe"] = l0_result
            if isinstance(receipt, dict) and receipt.get("activeDeviceProbe") is not None:
                attempt_record["activeDeviceProbe"] = receipt["activeDeviceProbe"]
            attempts.append(attempt_record)

            if decision.classification == "pass":
                overall_status = "PASS"
                verification_payload = None
                if verify:
                    req_ver = manager.verify_requirements(
                        api.VerificationRequirement(
                            workspace=workspace,
                            adapter=adapter,
                            required_gates=list(selected_gates),
                            run_id=status.run_id,
                            target=target,
                            candidate=candidate,
                            source=source,
                        )
                    ) if hasattr(manager, "verify_requirements") else verify_requirements(
                        api.VerificationRequirement(
                            workspace=workspace,
                            adapter=adapter,
                            required_gates=list(selected_gates),
                            run_id=status.run_id,
                            target=target,
                            candidate=candidate,
                            source=source,
                        ),
                        config=manager.config,
                        registry=manager.registry,
                        store=manager.evidence,
                    )
                    verification_payload = api.jsonable(req_ver)
                    if not req_ver.satisfied:
                        overall_status = req_ver.status.value
                result = {
                    "status": overall_status,
                    "workspace": workspace,
                    "adapter": adapter,
                    "gates": list(selected_gates),
                    "source": str(effective_source),
                    "selectedDeviceId": attempt_device,
                    "executionId": status.execution_id,
                    "runId": status.run_id,
                    "receiptPath": receipt_path,
                    "candidatePool": [c for c in candidates if c is not None],
                    "attempts": attempts,
                    "exhausted": False,
                    "deadlineExceeded": False,
                }
                if verification_payload is not None:
                    result["verification"] = verification_payload
                if isinstance(receipt, dict) and receipt.get("activeDeviceProbe") is not None:
                    result["activeDeviceProbe"] = receipt["activeDeviceProbe"]
                return result

            if deadline_exceeded:
                break

            if not decision.retryable:
                non_retry_status = decision.gate_status or (
                    "CANCELLED"
                    if status.state is api.ExecutionState.CANCELLED
                    else "INTERRUPTED"
                    if status.state is api.ExecutionState.INTERRUPTED
                    else "FAIL"
                )
                return {
                    "status": non_retry_status,
                    "workspace": workspace,
                    "adapter": adapter,
                    "gates": list(selected_gates),
                    "source": str(effective_source),
                    "selectedDeviceId": None,
                    "executionId": status.execution_id,
                    "runId": status.run_id,
                    "receiptPath": receipt_path,
                    "candidatePool": [c for c in candidates if c is not None],
                    "attempts": attempts,
                    "exhausted": False,
                    "deadlineExceeded": False,
                    "reason": decision.reason,
                }

            if _is_shared_software_env_failure(decision.classification, decision.reason):
                shared_key = (
                    decision.classification,
                    _normalize_shared_env_reason(decision.reason),
                )
                if shared_key in seen_shared_env_errors:
                    return {
                        "status": "BLOCKED_ENV",
                        "workspace": workspace,
                        "adapter": adapter,
                        "gates": list(selected_gates),
                        "source": str(effective_source),
                        "selectedDeviceId": None,
                        "executionId": status.execution_id,
                        "runId": status.run_id,
                        "receiptPath": receipt_path,
                        "candidatePool": [c for c in candidates if c is not None],
                        "attempts": attempts,
                        "exhausted": False,
                        "deadlineExceeded": False,
                        "sharedEnvErrorRepeated": True,
                        "reason": (
                            f"identical shared software/environment error repeated across cards "
                            f"({decision.classification}): {decision.reason}"
                        ),
                    }
                seen_shared_env_errors.add(shared_key)
    except KeyboardInterrupt as exc:
        cancel_status = None
        if active_execution_id is not None:
            try:
                cancel_status = manager.cancel(active_execution_id)
            except api.APIError:
                cancel_status = None
            attempts.append({
                "attemptIndex": active_index,
                "executionId": active_execution_id,
                "runId": cancel_status.run_id if cancel_status is not None else None,
                "deviceId": (
                    cancel_status.device_id
                    if cancel_status is not None and cancel_status.device_id is not None
                    else active_device
                ),
                "state": (
                    cancel_status.state.value
                    if cancel_status is not None
                    else api.ExecutionState.CANCELLED.value
                ),
                "gateStatus": None,
                "receiptPath": None,
                "retryable": False,
                "classification": "cancelled",
                "reason": str(exc) or "cancelled by signal",
            })
        last = attempts[-1] if attempts else {}
        return {
            "status": "CANCELLED",
            "workspace": workspace,
            "adapter": adapter,
            "gates": list(selected_gates),
            "source": str(effective_source),
            "selectedDeviceId": None,
            "executionId": last.get("executionId"),
            "runId": last.get("runId"),
            "receiptPath": last.get("receiptPath"),
            "candidatePool": [c for c in candidates if c is not None],
            "attempts": attempts,
            "exhausted": False,
            "deadlineExceeded": False,
            "reason": str(exc) or "cancelled by signal",
        }
    finally:
        if on_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    last = attempts[-1] if attempts else {}
    return {
        "status": "BLOCKED_ENV",
        "workspace": workspace,
        "adapter": adapter,
        "gates": list(selected_gates),
        "source": str(effective_source),
        "selectedDeviceId": None,
        "executionId": last.get("executionId"),
        "runId": last.get("runId"),
        "receiptPath": last.get("receiptPath"),
        "candidatePool": [c for c in candidates if c is not None],
        "attempts": attempts,
        "exhausted": True,
        "deadlineExceeded": deadline_exceeded,
        "reason": (
            f"overall deadline {deadline_seconds}s exceeded"
            if deadline_exceeded
            else f"all {len(attempts)} authorized candidate device(s) failed with retryable device-infra errors"
        ),
    }
