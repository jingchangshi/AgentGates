"""Thin V2 auto-failover controller over bounded authorized NPU devices.

This controller composes V2 ``ExecutionManager.submit``, ``wait``, ``cancel``,
``EvidenceStore.read``, and optional ``verify_requirements`` without adding a
parallel execution backend or receipt store. Each device attempt creates an
independent ``execution_id``, ``run_id``, and ``receipt.json`` bound to a
single physical device.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

from . import api_types as api
from .execution import ExecutionManager, _terminal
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

_NON_RETRYABLE_PROBE_CLASSIFICATIONS = frozenset({
    "device_probe_unattributed",
    "device_probe_timeout",
    "device_probe_failed",
    "device_probe_empty_output",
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

_NON_DEVICE_ONLY_HINTS = ("disk", "conda", "venv", "pip", "no space left on device")


@dataclass(frozen=True)
class FailoverDecision:
    retryable: bool
    classification: str
    reason: str
    gate_status: str | None = None


def _is_device_resource_detail(detail: str) -> bool:
    lower = detail.lower()
    if any(hint in lower for hint in _NON_DEVICE_ONLY_HINTS):
        return False
    if any(hint in lower for hint in _DEVICE_RESOURCE_HINTS):
        return True
    return False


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

    if "DEPENDENCY_NOT_PASSED" in failures:
        return False, "dependency_not_passed", "DEPENDENCY_NOT_PASSED"
    if "CONFIG_CHECK_MISSING" in failures:
        return False, "config_check_missing", "CONFIG_CHECK_MISSING"
    if any("quarantined" in item.lower() for item in failures):
        return False, "quarantined_recipe", "; ".join(failures)

    for item in failures:
        if "resource busy: npu:" in item.lower():
            return True, "device_lease_busy", item

    if "CONFIG_CHECK_FAILED" in failures:
        if cfg_obs is not None:
            category = str(cfg_obs.get("category") or "")
            detail = str(cfg_obs.get("detail") or "")
            if category == "DEVICE":
                cause = _cause_from_detail(detail, "device_unavailable")
                return True, cause, detail or cfg_reason or cause
            if category == "RESOURCE":
                if _is_device_resource_detail(detail):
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
    if abort_kind in CONFIRMED_DEVICE_INFRA_CAUSES:
        return True, abort_kind, str(abort.get("reason") or obs.get("error") or abort_kind)

    probe_obs = obs.get("deviceProbe") if isinstance(obs.get("deviceProbe"), dict) else {}
    for raw_cause in (
        obs.get("deviceInfraCause"),
        obs.get("failoverCause"),
        obs.get("classification"),
        probe_obs.get("classification"),
    ):
        if raw_cause is None:
            continue
        norm = str(raw_cause).strip().lower()
        if norm in CONFIRMED_DEVICE_INFRA_CAUSES:
            return True, norm, str(obs.get("error") or cfg_reason or norm)
        if norm in _NON_RETRYABLE_PROBE_CLASSIFICATIONS:
            return False, norm, str(obs.get("error") or cfg_reason or norm)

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
            obs.get("deviceOccupancy") == "quarantined"
            or health.get("outcome") in {"deadline_unreclaimable", "cleanup_incomplete"}
            or any(tok in err_msg for tok in ("quarantine", "device", "npu", "lease", "reap"))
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
        return FailoverDecision(
            False, "interrupted", status.exit_reason or "execution interrupted"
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
            if ("source:" in lower or "build:" in lower) and "npu:" not in lower:
                return FailoverDecision(False, "non_device_resource_busy", exit_reason)
            return FailoverDecision(True, "device_lease_busy", exit_reason)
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


def resolve_device_pool(
    manager: ExecutionManager,
    workspace_id: str,
    adapter_id: str,
    gates: list[str],
    device_pool: list[str] | tuple[str, ...] | None = None,
    *,
    target: str | None = None,
    candidate: str | None = None,
) -> tuple[bool, list[str | None]]:
    """Validate request and resolve bounded authorized candidate device pool."""
    workspace, manifest, ordered, _binding = manager._resolve(
        workspace_id, adapter_id, list(gates), target, candidate
    )
    needs_device = adapter_id.endswith("-npu") and any(
        manifest.resolve_recipe(manifest.gates[gate_id]["recipeId"], workspace.source_root).uses_device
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
    gates: list[str],
    device_pool: list[str] | tuple[str, ...] | None = None,
    deadline_seconds: float = 1800.0,
    poll_interval: float = 1.0,
    request_id_prefix: str | None = None,
    target: str | None = None,
    candidate: str | None = None,
    verify: bool = False,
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

    _needs_device, candidates = resolve_device_pool(
        manager,
        workspace,
        adapter,
        gates,
        device_pool,
        target=target,
        candidate=candidate,
    )

    deadline = clock.monotonic() + float(deadline_seconds)
    attempts: list[dict] = []
    deadline_exceeded = False

    for index, device_id in enumerate(candidates):
        remaining = deadline - clock.monotonic()
        if remaining <= 0:
            deadline_exceeded = True
            break

        req_id = None
        if request_id_prefix:
            req_id = f"{request_id_prefix}-{index}-{device_id if device_id is not None else 'none'}"

        status = manager.submit(
            api.ExecutionRequest(
                workspace=workspace,
                adapter=adapter,
                gates=list(gates),
                request_id=req_id,
                target=target,
                candidate=candidate,
                device_id=device_id,
            )
        )

        while not _terminal(status.state.value):
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                deadline_exceeded = True
                status = manager.cancel(status.execution_id)
                break
            wait_step = min(float(poll_interval), remaining, 60.0)
            status = manager.wait(status.execution_id, timeout=wait_step).status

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
        attempts.append(attempt_record)

        if decision.classification == "pass":
            overall_status = "PASS"
            verification_payload = None
            if verify:
                req_ver = manager.verify_requirements(
                    api.VerificationRequirement(
                        workspace=workspace,
                        adapter=adapter,
                        required_gates=list(gates),
                        run_id=status.run_id,
                        target=target,
                        candidate=candidate,
                    )
                ) if hasattr(manager, "verify_requirements") else verify_requirements(
                    api.VerificationRequirement(
                        workspace=workspace,
                        adapter=adapter,
                        required_gates=list(gates),
                        run_id=status.run_id,
                        target=target,
                        candidate=candidate,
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
                "gates": list(gates),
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
                "gates": list(gates),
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

    last = attempts[-1] if attempts else {}
    return {
        "status": "BLOCKED_ENV",
        "workspace": workspace,
        "adapter": adapter,
        "gates": list(gates),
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
