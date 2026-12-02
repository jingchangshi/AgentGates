"""Unit, mock-device, lock-conflict, fault-injection, and auth boundary tests for failover."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_gates import api_types as api
from agent_gates import device_runtime, engine
from agent_gates import worker as worker_mod
from agent_gates.cli import main
from agent_gates.config import from_mapping
from agent_gates.execution import ExecutionManager
from agent_gates.failover import classify_failover_eligibility, resolve_device_pool, run_pool
from agent_gates.locking import ResourceLock, lock_path
from agent_gates.manifest import digest
from agent_gates.registry import Registry

PYTHON = sys.executable


class InlineFakeSystemd:
    """Fake systemd that executes real worker runs synchronously on submit."""

    class SystemdUnavailable(RuntimeError):
        pass

    def __init__(self, runner):
        self.runner = runner
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.running: set[str] = set()

    def available(self):
        return True, "ok"

    def start(self, execution_id):
        self.started.append(execution_id)
        self.running.add(execution_id)
        if self.runner is not None:
            self.runner(execution_id)
            self.running.discard(execution_id)

    def stop(self, execution_id):
        self.stopped.append(execution_id)
        self.running.discard(execution_id)

    def properties(self, execution_id, *names):
        state = "active" if execution_id in self.running else "inactive"
        return {"ActiveState": state, "SubState": state, "Result": "success"}


class ClassifyFailoverTests(unittest.TestCase):
    @staticmethod
    def _status(state=api.ExecutionState.FINISHED, *, run_id="r" * 32, exit_reason="completed"):
        return api.ExecutionStatus(
            execution_id="e" * 32,
            state=state,
            workspace="ws",
            adapter="test-npu",
            gates=["npu"],
            run_id=run_id,
            exit_reason=exit_reason,
            device_id="2",
        )

    def test_confirmed_device_infra_causes_are_retryable(self):
        # 1. RESOURCE_BUSY from worker LockBusy
        res_busy = classify_failover_eligibility(
            self._status(run_id=None, exit_reason="RESOURCE_BUSY: resource busy: npu:2"),
            None,
        )
        self.assertTrue(res_busy.retryable)
        self.assertEqual(res_busy.classification, "device_lease_busy")

        # 2. Whole-recipe LockBusy inside Engine.run receipt
        receipt_busy = {
            "status": "BLOCKED_ENV",
            "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                       "failures": ["resource busy: npu:2 (waited 0.0s of 0.0s)"],
                       "observations": {}}],
        }
        d_busy = classify_failover_eligibility(self._status(), receipt_busy)
        self.assertTrue(d_busy.retryable)
        self.assertEqual(d_busy.classification, "device_lease_busy")

        # 3. Health-monitor abort kinds
        for kind in ("device_missing", "device_error", "external_occupancy",
                     "occupancy_unknown", "probe_unavailable"):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{
                    "gateId": "npu",
                    "status": "BLOCKED_ENV",
                    "failures": ["BLOCKED_EXIT_CODE: 75"],
                    "observations": {
                        "healthMonitoring": {"abort": {"kind": kind, "reason": f"fault {kind}"}}
                    },
                }],
            }
            dec = classify_failover_eligibility(self._status(), receipt)
            self.assertTrue(dec.retryable, kind)
            self.assertEqual(dec.classification, kind)

        # 4. Quarantine / occupancy / explicit classification causes
        for obs, expected in (
            ({"errorCategory": "occupancy", "deviceOccupancy": "quarantined"}, "device_quarantined"),
            ({"classification": "BUSY_DEVICE_NOT_RESPONDING"}, "busy_device_not_responding"),
            ({"deviceInfraCause": "device_unavailable"}, "device_unavailable"),
            ({"deviceInfraCause": "device_resource_rejected"}, "device_resource_rejected"),
        ):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                           "failures": ["BLOCKED_EXIT_CODE: 75"], "observations": obs}],
            }
            dec = classify_failover_eligibility(self._status(), receipt)
            self.assertTrue(dec.retryable, obs)
            self.assertEqual(dec.classification, expected)

        # 5. configObservation DEVICE and device-related RESOURCE
        for cfg_obs, expected in (
            ({"category": "DEVICE", "detail": "Ascend device 2 is missing"}, "device_unavailable"),
            ({"category": "RESOURCE", "detail": "NPU HBM allocation rejected on card 2"}, "device_resource_rejected"),
        ):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                           "failures": ["CONFIG_CHECK_FAILED"],
                           "configObservation": cfg_obs, "observations": {}}],
            }
            dec = classify_failover_eligibility(self._status(), receipt)
            self.assertTrue(dec.retryable, cfg_obs)
            self.assertEqual(dec.classification, expected)

    def test_non_retryable_outcomes_and_bare_exit_75_never_fail_over(self):
        # Cancelled & Interrupted
        self.assertFalse(classify_failover_eligibility(
            self._status(state=api.ExecutionState.CANCELLED, run_id=None), None
        ).retryable)
        self.assertFalse(classify_failover_eligibility(
            self._status(state=api.ExecutionState.INTERRUPTED, run_id=None), None
        ).retryable)

        # Source/build lock busy is NOT device-specific
        self.assertFalse(classify_failover_eligibility(
            self._status(run_id=None, exit_reason="RESOURCE_BUSY: resource busy: source:/repo"),
            None,
        ).retryable)

        # PASS / FAIL / STALE / INVALID_EVIDENCE / NOT_RUN
        for status_val in ("PASS", "FAIL", "STALE", "INVALID_EVIDENCE", "NOT_RUN"):
            receipt = {
                "status": status_val,
                "gates": [{"gateId": "npu", "status": status_val, "failures": ["TIMEOUT"]}],
            }
            dec = classify_failover_eligibility(self._status(), receipt)
            self.assertFalse(dec.retryable, status_val)

        # Bare exit 75 without confirmed device-infra classification (even with notOpened window)
        bare_75 = {
            "status": "BLOCKED_ENV",
            "gates": [{
                "gateId": "npu",
                "status": "BLOCKED_ENV",
                "failures": ["BLOCKED_EXIT_CODE: 75"],
                "configReason": "some failure",
                "deviceWindow": {"notOpened": True, "occupancy": "unknown"},
                "observations": {"exitCodeZero": False},
            }],
        }
        dec_75 = classify_failover_eligibility(self._status(), bare_75)
        self.assertFalse(dec_75.retryable)
        self.assertEqual(dec_75.classification, "unconfirmed_blocked_env")

        # Non-device configObservation categories
        for cat in ("CONFIG", "DEPENDENCY", "TARGET", "CACHE"):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                           "failures": ["CONFIG_CHECK_FAILED"],
                           "configObservation": {"category": cat, "detail": f"bad {cat.lower()}"},
                           "observations": {}}],
            }
            self.assertFalse(classify_failover_eligibility(self._status(), receipt).retryable, cat)

        # Mixed RESOURCE hints containing non-device keywords must NOT fail over
        for detail in (
            "disk full for device cache",
            "venv missing for npu device",
            "pip wheel missing on card 2",
            "conda environment corrupt for device",
            "Errno 28: No space left on device",
            "No space left on device",
        ):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                           "failures": ["CONFIG_CHECK_FAILED"],
                           "configObservation": {"category": "RESOURCE", "detail": detail},
                           "observations": {}}],
            }
            dec = classify_failover_eligibility(self._status(), receipt)
            self.assertFalse(dec.retryable, detail)
            self.assertEqual(dec.classification, "non_device_resource_error")

        # failoverCause values emitted by host gates classify accurately
        for cause in (
            "external_occupancy",
            "probe_unavailable",
            "device_missing",
            "device_unavailable",
            "device_error",
            "device_quarantined",
            "device_lease_busy",
        ):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                           "failures": ["BLOCKED_EXIT_CODE: 75"],
                           "observations": {"exitCodeZero": False, "failoverCause": cause}}],
            }
            dec = classify_failover_eligibility(self._status(), receipt)
            self.assertTrue(dec.retryable, cause)
            self.assertEqual(dec.classification, cause)

        # Unattributed / failed / timeout / empty probes
        for probe_cls in ("DEVICE_PROBE_UNATTRIBUTED", "DEVICE_PROBE_TIMEOUT",
                          "DEVICE_PROBE_FAILED", "DEVICE_PROBE_EMPTY_OUTPUT"):
            receipt = {
                "status": "BLOCKED_ENV",
                "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                           "failures": ["BLOCKED_EXIT_CODE: 75"],
                           "observations": {"classification": probe_cls}}],
            }
            self.assertFalse(classify_failover_eligibility(self._status(), receipt).retryable, probe_cls)


class FailoverIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "model.py").write_text("x = 1\n")
        self.state_dir = self.root / "state"
        self.evidence_dir = self.root / "evidence"
        self.lock_dir = self.root / "locks"
        self.device_lock_dir = self.root / "device-locks"
        self.state_dir.mkdir()
        self.evidence_dir.mkdir()
        self.lock_dir.mkdir()
        self.device_lock_dir.mkdir()
        self.adapters_dir = self.root / "adapters"
        self.pack = self.adapters_dir / "mock-npu"
        (self.pack / "scripts").mkdir(parents=True)

    def _build_manager(self, gate_code: str, *, windowed: bool = True,
                       global_devices=None, ws_devices=None):
        script = self.pack / "scripts/gate.py"
        script.write_text(gate_code, encoding="utf-8")
        recipe = {
            "id": "mock.run",
            "cwd": "source",
            "timeout": 30,
            "blockedExitCodes": [75],
            "argv": [PYTHON, "-I", "{pack}/scripts/gate.py"],
        }
        if windowed:
            recipe["deviceWindow"] = {"waitSeconds": 0.1}
        manifest = {
            "schemaVersion": 1,
            "id": "mock-npu",
            "version": "1",
            "files": {"scripts/gate.py": digest(script)},
            "permissions": {"sourceWrite": False, "hostExecution": True},
            "recipes": [recipe],
            "gates": [{
                "id": "mock-device",
                "recipeId": "mock.run",
                "gateType": "deterministic-test",
                "observationChecks": {"exitCodeZero": True},
            }],
        }
        (self.pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        ws_cfg = {"source_root": str(self.source), "adapters": ["mock-npu"]}
        if ws_devices:
            ws_cfg.update(ws_devices)
        body = {
            "schema_version": 1,
            "state_root": str(self.state_dir),
            "evidence_root": str(self.evidence_dir),
            "lock_root": str(self.lock_dir),
            "adapters": {"mock-npu": {}},
            "workspaces": {"ws": ws_cfg},
            "worker": {"backend": "systemd", "max_concurrent": 2, "python": PYTHON},
        }
        if global_devices:
            body["devices"] = global_devices
        cfg = from_mapping(body, path=self.root / "config.toml")
        registry = Registry(self.adapters_dir)
        manager_holder: dict[str, ExecutionManager] = {}

        def _run_inline(execution_id: str) -> None:
            mgr = manager_holder["mgr"]
            exec_engine = engine.Engine(
                registry=registry,
                store=mgr.evidence,
                lock_root=cfg.lock_root,
                device_lock_root=self.device_lock_dir,
            )
            with patch.dict(
                engine.DEVICE_ADAPTERS, {"mock-npu": "MOCK_NPU_DEVICE_ID"}, clear=False
            ):
                worker_mod.run_execution(
                    execution_id, store=mgr.store, config=cfg, engine=exec_engine
                )

        systemd = InlineFakeSystemd(_run_inline)
        manager = ExecutionManager(cfg, registry=registry, systemd=systemd)
        manager_holder["mgr"] = manager
        return manager, cfg

    def test_lock_conflict_failover_produces_independent_executions_and_receipts(self):
        # Real whole-recipe LockBusy on Card 2 fails over to Card 3 and passes.
        code = (
            "import json, os\n"
            "print(json.dumps({'device': os.environ['MOCK_NPU_DEVICE_ID']}))\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        with ResourceLock("npu:2", self.device_lock_dir):
            result = run_pool(
                manager,
                workspace="ws",
                adapter="mock-npu",
                gates=["mock-device"],
                request_id_prefix="lock-test",
                poll_interval=0.1,
            )
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(result["selectedDeviceId"], "3")
        self.assertEqual(len(result["attempts"]), 2)
        first, second = result["attempts"]
        self.assertEqual(first["deviceId"], "2")
        self.assertTrue(first["retryable"])
        self.assertEqual(first["classification"], "device_lease_busy")
        self.assertEqual(second["deviceId"], "3")
        self.assertEqual(second["classification"], "pass")
        self.assertNotEqual(first["executionId"], second["executionId"])
        self.assertNotEqual(first["runId"], second["runId"])
        self.assertNotEqual(first["receiptPath"], second["receiptPath"])
        r1 = manager.evidence.read(first["runId"])
        r2 = manager.evidence.read(second["runId"])
        self.assertEqual(r1["authorizedDeviceId"], "2")
        self.assertEqual(r2["authorizedDeviceId"], "3")
        self.assertEqual(r2["status"], "PASS")
        # Card 2 lease was never leaked.
        with ResourceLock("npu:2", self.device_lock_dir):
            pass

    def test_quarantine_failover_preserves_residue_and_switches_to_next_card(self):
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import json, os, sys\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            "from agent_gates import device_runtime\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "try:\n"
            "    with device_runtime.open_device_window(dev, wait_seconds=0) as fin:\n"
            "        _, win = fin()\n"
            "    print(json.dumps({'device': dev, 'deviceWindow': win}))\n"
            "except device_runtime.DeviceRuntimeError as exc:\n"
            "    print(json.dumps({'error': str(exc), 'errorCategory': exc.category,\n"
            "                      'deviceOccupancy': exc.occupancy}))\n"
            "    raise SystemExit(75)\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=True,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        residue = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
        try:
            ident = device_runtime.process_identity(residue.pid)
            assert ident is not None
            lease_2 = lock_path("npu:2", self.device_lock_dir)
            lease_2.parent.mkdir(parents=True, exist_ok=True)
            marker_2 = device_runtime.quarantine_path(lease_2)
            marker_2.write_text(json.dumps({
                "schema": device_runtime.QUARANTINE_SCHEMA,
                "resource": "npu:2",
                "device": "2",
                "reason": "unreapable residue from prior run",
                "recordedAt": "2026-01-01T00:00:00Z",
                "processes": [ident],
            }), encoding="utf-8")

            with patch.object(device_runtime, "device_occupancy", return_value="free"):
                result = run_pool(
                    manager,
                    workspace="ws",
                    adapter="mock-npu",
                    gates=["mock-device"],
                    verify=True,
                    poll_interval=0.1,
                )
            self.assertEqual(result["status"], "PASS", result)
            self.assertEqual(result["selectedDeviceId"], "3")
            self.assertEqual(result["attempts"][0]["classification"], "device_quarantined")
            self.assertTrue(result["verification"]["satisfied"])
            self.assertIsNone(residue.poll(), "failover must never touch the residue process")
            self.assertTrue(marker_2.exists())
        finally:
            residue.kill()
            residue.wait(timeout=5)

    def test_fault_injection_and_exhaustion_returns_blocked_env_with_all_attempts(self):
        code = (
            "import json, os\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "print(json.dumps({\n"
            "    'device': dev,\n"
            "    'healthMonitoring': {'abort': {'kind': 'device_error', 'reason': f'fault on {dev}'}},\n"
            "    'errorCategory': 'environment',\n"
            "}))\n"
            "raise SystemExit(75)\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        result = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            poll_interval=0.1,
        )
        self.assertEqual(result["status"], "BLOCKED_ENV")
        self.assertTrue(result["exhausted"])
        self.assertFalse(result["deadlineExceeded"])
        self.assertEqual([a["deviceId"] for a in result["attempts"]], ["2", "3"])
        for attempt in result["attempts"]:
            self.assertEqual(attempt["classification"], "device_error")
            self.assertTrue(Path(attempt["receiptPath"]).is_file())

    def test_bare_exit_75_and_numeric_fail_never_trigger_failover(self):
        # 1. Bare exit 75 with no confirmed device-infra classification
        manager_75, _ = self._build_manager(
            "raise SystemExit(75)\n",
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        res_75 = run_pool(
            manager_75, workspace="ws", adapter="mock-npu", gates=["mock-device"]
        )
        self.assertEqual(res_75["status"], "BLOCKED_ENV")
        self.assertEqual(len(res_75["attempts"]), 1)
        self.assertEqual(res_75["attempts"][0]["classification"], "unconfirmed_blocked_env")
        self.assertFalse(res_75["exhausted"])

        # 2. Ordinary numeric/assertion failure (exit 1)
        manager_fail, _ = self._build_manager(
            "import sys; print('numeric mismatch', file=sys.stderr); raise SystemExit(1)\n",
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        res_fail = run_pool(
            manager_fail, workspace="ws", adapter="mock-npu", gates=["mock-device"]
        )
        self.assertEqual(res_fail["status"], "FAIL")
        self.assertEqual(len(res_fail["attempts"]), 1)
        self.assertEqual(res_fail["attempts"][0]["classification"], "fail")

    def test_card_0_and_card_1_authorization_boundary(self):
        # Even when global [devices] defaults to Card 1 and omits allowed_npu_devices,
        # workspace locked to [2] must NEVER select Card 0 or Card 1 and must
        # reject explicit --device-pool containing 0 or 1 immediately.
        code = "import json; print(json.dumps({'ok': True}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            global_devices={"default_npu_device": 1},
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
        )
        for bad_pool in (["0"], ["1"], ["0", "1", "2"], ["2", "1"]):
            with self.assertRaises(api.APIError) as caught:
                run_pool(
                    manager,
                    workspace="ws",
                    adapter="mock-npu",
                    gates=["mock-device"],
                    device_pool=bad_pool,
                )
            self.assertIs(caught.exception.code, api.ErrorCode.DEVICE_NOT_AUTHORIZED)
        self.assertEqual(manager.systemd.started, [])

        _, pool = resolve_device_pool(manager, "ws", "mock-npu", ["mock-device"])
        self.assertEqual(pool, ["2"])

        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["selectedDeviceId"], "2")

    def test_overall_deadline_stops_run_pool_and_marks_deadline_exceeded(self):
        code = (
            "import json\n"
            "print(json.dumps({'deviceInfraCause': 'device_unavailable'}))\n"
            "raise SystemExit(75)\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )

        class _Clock:
            def __init__(self):
                self.calls = 0

            def monotonic(self):
                self.calls += 1
                # First call sets deadline = 10.0; second call lets attempt 0
                # start at 1.0; third call (before attempt 1) exceeds deadline.
                return 0.0 if self.calls == 1 else (1.0 if self.calls == 2 else 20.0)

        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            deadline_seconds=10.0,
            time_mod=_Clock(),
        )
        self.assertEqual(res["status"], "BLOCKED_ENV")
        self.assertTrue(res["deadlineExceeded"])
        self.assertTrue(res["exhausted"])
        self.assertEqual(len(res["attempts"]), 1)

    def test_overall_deadline_mid_run_cancels_active_attempt(self):
        code = "import json; print(json.dumps({'ok': True}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        # Leave worker active in systemd so wait loop runs and hits deadline.
        manager.systemd.runner = None

        class _MidRunClock:
            def __init__(self):
                self.calls = 0

            def monotonic(self):
                self.calls += 1
                # 1: deadline = 10.0; 2: pre-attempt remaining=9.0; 3: wait-loop expired!
                return 0.0 if self.calls == 1 else (1.0 if self.calls == 2 else 15.0)

        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            deadline_seconds=10.0,
            time_mod=_MidRunClock(),
        )
        self.assertEqual(res["status"], "BLOCKED_ENV")
        self.assertTrue(res["deadlineExceeded"])
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(res["attempts"][0]["state"], "CANCELLED")
        self.assertEqual(len(manager.systemd.stopped), 1)

    def test_cli_run_pool_invokes_controller_and_emits_json(self):
        code = "import json; print(json.dumps({'ok': True}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
        )
        with patch("agent_gates.cli.ExecutionManager", return_value=manager):
            from io import StringIO
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main([
                    "run-pool",
                    "--workspace", "ws",
                    "--adapter", "mock-npu",
                    "--gate", "mock-device",
                    "--device-pool", "2",
                    "--deadline-seconds", "120",
                    "--poll-interval", "0.2",
                    "--json",
                ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["selectedDeviceId"], "2")

    def test_cli_run_pool_rejects_unauthorized_card_0_with_exit_2(self):
        code = "import json; print(json.dumps({'ok': True}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            global_devices={"default_npu_device": 1},
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
        )
        with patch("agent_gates.cli.ExecutionManager", return_value=manager):
            from io import StringIO
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main([
                    "run-pool",
                    "--workspace", "ws",
                    "--adapter", "mock-npu",
                    "--gate", "mock-device",
                    "--device-pool", "0,2",
                    "--json",
                ])
        self.assertEqual(rc, 2)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["code"], "DEVICE_NOT_AUTHORIZED")
        self.assertEqual(manager.systemd.started, [])

    def test_real_kernel_timeout_never_triggers_failover(self):
        code = "import time; time.sleep(5)\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        manifest_path = self.pack / "manifest.json"
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw["recipes"][0]["timeout"] = 1
        manifest_path.write_text(json.dumps(raw), encoding="utf-8")

        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(res["attempts"][0]["classification"], "fail")

    def test_run_pool_rejects_non_finite_deadline_and_poll_interval(self):
        code = "import json; print(json.dumps({'ok': True}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
        )
        for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True):
            with self.assertRaises(api.APIError) as caught_deadline:
                run_pool(
                    manager,
                    workspace="ws",
                    adapter="mock-npu",
                    gates=["mock-device"],
                    deadline_seconds=bad,
                )
            self.assertIs(caught_deadline.exception.code, api.ErrorCode.INVALID_REQUEST)
            with self.assertRaises(api.APIError) as caught_poll:
                run_pool(
                    manager,
                    workspace="ws",
                    adapter="mock-npu",
                    gates=["mock-device"],
                    poll_interval=bad,
                )
            self.assertIs(caught_poll.exception.code, api.ErrorCode.INVALID_REQUEST)

        with patch("agent_gates.cli.ExecutionManager", return_value=manager):
            from io import StringIO
            for args in (
                ["--deadline-seconds", "nan"],
                ["--deadline-seconds", "inf"],
                ["--poll-interval", "nan"],
                ["--poll-interval", "inf"],
            ):
                buf = StringIO()
                with patch("sys.stdout", buf):
                    rc = main([
                        "run-pool",
                        "--workspace", "ws",
                        "--adapter", "mock-npu",
                        "--gate", "mock-device",
                        *args,
                        "--json",
                    ])
                self.assertEqual(rc, 2, args)
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["code"], "INVALID_REQUEST", args)
        self.assertEqual(manager.systemd.started, [])


if __name__ == "__main__":
    unittest.main()
