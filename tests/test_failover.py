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
        # 1. RESOURCE_BUSY from worker LockBusy (space and underscore forms)
        for reason in (
            "RESOURCE_BUSY: resource busy: npu:2",
            "RESOURCE_BUSY: npu:2",
        ):
            res_busy = classify_failover_eligibility(
                self._status(run_id=None, exit_reason=reason),
                None,
            )
            self.assertTrue(res_busy.retryable, reason)
            self.assertEqual(res_busy.classification, "device_lease_busy", reason)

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

        # Source/build/other non-device lock busy is NOT device-specific
        for non_dev in (
            "RESOURCE_BUSY: resource busy: source:/repo",
            "RESOURCE_BUSY: resource busy: build:/repo/build",
            "RESOURCE_BUSY: resource busy: msprof:/tmp/lock",
            "RESOURCE_BUSY: resource busy: unknown",
            "RESOURCE_BUSY: msprof:0",
            "RESOURCE_BUSY: build:lock",
            "RESOURCE_BUSY: source:lock",
        ):
            dec_busy = classify_failover_eligibility(
                self._status(run_id=None, exit_reason=non_dev),
                None,
            )
            self.assertFalse(dec_busy.retryable, non_dev)
            self.assertEqual(dec_busy.classification, "non_device_resource_busy")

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

        # Mixed RESOURCE/DEVICE hints containing non-device keywords must NOT fail over
        for cat in ("RESOURCE", "DEVICE"):
            for detail in (
                "disk full for device cache",
                "venv missing for npu device",
                "pip wheel missing on card 2",
                "conda environment corrupt for device",
                "Errno 28: No space left on device",
                "No space left on device",
                "CANN set_env.sh missing for npu",
                "ptoas toolchain mismatch on device 2",
                "cmake failed for npu build",
                "torch_npu version mismatch on device 2",
                "python ModuleNotFoundError: No module named torch_npu",
                "ImportError: libascendcl.so missing",
                "probe_env_error: broken probe python",
            ):
                receipt = {
                    "status": "BLOCKED_ENV",
                    "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                               "failures": ["CONFIG_CHECK_FAILED"],
                               "configObservation": {"category": cat, "detail": detail},
                               "observations": {}}],
                }
                dec = classify_failover_eligibility(self._status(), receipt)
                self.assertFalse(dec.retryable, f"{cat}: {detail}")

        # Missing host tool (npu-smi) is non-retryable
        smi_missing = {
            "status": "BLOCKED_ENV",
            "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                       "failures": ["BLOCKED_EXIT_CODE: 75"],
                       "observations": {
                           "error": "smi tool not found: npu-smi",
                           "errorCategory": "environment",
                           "failoverCause": "non_device_host_tool_missing",
                       }}],
        }
        dec_smi = classify_failover_eligibility(self._status(), smi_missing)
        self.assertFalse(dec_smi.retryable)
        self.assertEqual(dec_smi.classification, "non_device_host_tool_missing")

        # active_probe_timeout is retryable while preserving timeout classification
        active_to = {
            "status": "BLOCKED_ENV",
            "gates": [{"gateId": "npu", "status": "BLOCKED_ENV",
                       "failures": ["BLOCKED_EXIT_CODE: 75"],
                       "observations": {
                           "error": "active probe timed out after 30s on card 2",
                           "failoverCause": "active_probe_timeout",
                       }}],
        }
        dec_ato = classify_failover_eligibility(self._status(), active_to)
        self.assertTrue(dec_ato.retryable)
        self.assertEqual(dec_ato.classification, "active_probe_timeout")

        # Explicit numerical/test failure overrides BLOCKED_ENV / health abort
        numeric_masked = {
            "status": "BLOCKED_ENV",
            "gates": [{
                "gateId": "npu",
                "status": "BLOCKED_ENV",
                "failures": ["BLOCKED_EXIT_CODE: 75"],
                "observations": {
                    "numericalFailurePreserved": True,
                    "numericalOk": False,
                    "testsFailed": 1,
                    "healthMonitoring": {"abort": {"kind": "device_error", "reason": "late warning"}},
                },
            }],
        }
        dec_num = classify_failover_eligibility(self._status(), numeric_masked)
        self.assertFalse(dec_num.retryable)
        self.assertEqual(dec_num.classification, "fail")
        self.assertEqual(dec_num.gate_status, "FAIL")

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
        fake_smi = self.root / "bin" / "fake-npu-smi"
        fake_smi.parent.mkdir(parents=True, exist_ok=True)
        fake_smi.write_text(
            f"#!{PYTHON}\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('2       0        2            Ascend950PR')\n"
            "    print('3       0        3            Ascend950PR')\n"
            "elif args[:3] == ['info', '-t', 'proc-mem']:\n"
            "    print('NPU ID : 3')\n"
            "    print('No process in device.')\n"
            "elif args[:3] == ['info', '-t', 'health']:\n"
            "    print('Health : OK')\n"
            "else:\n"
            "    print('OK')\n",
            encoding="utf-8",
        )
        fake_smi.chmod(0o755)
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
            global_devices={"smi_command": str(fake_smi)},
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

    def test_shared_env_error_repeated_on_two_cards_halts_failover(self):
        code = (
            "import json, os\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "print(json.dumps({\n"
            "    'device': dev,\n"
            "    'failoverCause': 'probe_unavailable',\n"
            "    'error': f'npu-smi info -m exited 1 on card {dev}: driver rpc failed',\n"
            "}))\n"
            "raise SystemExit(75)\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3, 4], "default_npu_device": 2},
        )
        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            poll_interval=0.1,
        )
        self.assertEqual(res["status"], "BLOCKED_ENV")
        self.assertFalse(res["exhausted"])
        self.assertTrue(res.get("sharedEnvErrorRepeated"))
        self.assertEqual([a["deviceId"] for a in res["attempts"]], ["2", "3"])

    def test_active_probe_timeout_retries_next_card_within_deadline(self):
        code = (
            "import json, os\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "if dev == '2':\n"
            "    print(json.dumps({\n"
            "        'failoverCause': 'active_probe_timeout',\n"
            "        'error': 'active probe timed out after 30s on card 2',\n"
            "    }))\n"
            "    raise SystemExit(75)\n"
            "print(json.dumps({'ok': True, 'device': dev}))\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            poll_interval=0.1,
        )
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["selectedDeviceId"], "3")
        self.assertEqual(res["attempts"][0]["classification"], "active_probe_timeout")
        self.assertTrue(res["attempts"][0]["retryable"])

    def test_source_identity_locked_across_failover_retries(self):
        code = (
            "import json, os\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "if dev == '2':\n"
            f"    with open({str(self.source / 'model.py')!r}, 'w') as f:\n"
            "        f.write('x = 2  # edited mid-retry!\\n')\n"
            "    print(json.dumps({'deviceInfraCause': 'device_error', 'error': 'fault on 2'}))\n"
            "    raise SystemExit(75)\n"
            "print(json.dumps({'ok': True}))\n"
        )
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            poll_interval=0.1,
        )
        self.assertEqual(res["status"], "STALE")
        self.assertFalse(res["exhausted"])
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(len(manager.systemd.started), 1)
        self.assertIn("SOURCE_IDENTITY_CHANGED", res["reason"])

    def test_manual_keyboard_interrupt_cancels_active_worker_without_retry(self):
        code = "import json; print(json.dumps({'ok': True}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
        )
        manager.systemd.runner = None
        with patch.object(manager, "wait", side_effect=KeyboardInterrupt("operator ctrl-c")):
            res = run_pool(
                manager,
                workspace="ws",
                adapter="mock-npu",
                gates=["mock-device"],
                poll_interval=0.1,
            )
        self.assertEqual(res["status"], "CANCELLED")
        self.assertFalse(res["exhausted"])
        self.assertEqual(len(manager.systemd.started), 1)
        self.assertEqual(len(manager.systemd.stopped), 1)
        self.assertEqual(res["attempts"][0]["state"], "CANCELLED")

    def test_cli_run_pool_all_flag_expands_all_gates(self):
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
                    "--all",
                    "--verify-requirements",
                    "--json",
                ])
        self.assertEqual(rc, 0, buf.getvalue())
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["gates"], ["mock-device"])
        self.assertTrue(payload["verification"]["satisfied"])

    def test_run_pool_linked_worktree_source_selection_and_rejection(self):
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        subprocess.run(["git", "-C", str(self.source), "init", "-q"], check=True, env=env)
        subprocess.run(["git", "-C", str(self.source), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(self.source), "commit", "-q", "-m", "init"], check=True, env=env)
        wt = self.root / "source-wt"
        subprocess.run(
            ["git", "-C", str(self.source), "worktree", "add", "-q", "-b", "wt-branch", str(wt)],
            check=True,
            env=env,
        )
        other_repo = self.root / "unrelated-repo"
        other_repo.mkdir()
        (other_repo / "model.py").write_text("x = 9\n")
        subprocess.run(["git", "-C", str(other_repo), "init", "-q"], check=True, env=env)
        subprocess.run(["git", "-C", str(other_repo), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(other_repo), "commit", "-q", "-m", "init"], check=True, env=env)
        wt_link = self.root / "source-wt-link"
        wt_link.symlink_to(wt)

        code = "import json, os; print(json.dumps({'ok': True, 'cwd': os.getcwd()}))\n"
        manager, _ = self._build_manager(
            code,
            windowed=False,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
        )
        res = run_pool(
            manager,
            workspace="ws",
            adapter="mock-npu",
            gates=["mock-device"],
            source=str(wt),
            verify=True,
        )
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(Path(res["source"]).resolve(), wt.resolve())
        self.assertTrue(res["verification"]["satisfied"])
        receipt = manager.evidence.read(res["runId"])
        self.assertEqual(Path(receipt["source"]["root"]).resolve(), wt.resolve())

        for bad_source in (str(other_repo), str(wt_link), str(self.root / "missing")):
            with self.assertRaises(api.APIError) as caught:
                run_pool(
                    manager,
                    workspace="ws",
                    adapter="mock-npu",
                    gates=["mock-device"],
                    source=bad_source,
                )
            self.assertIs(caught.exception.code, api.ErrorCode.INVALID_REQUEST, bad_source)

    def test_v1_cli_and_worker_align_configured_device_lock_root(self):
        from agent_gates import cli as cli_mod
        shared_locks = self.root / "shared-dev-locks"
        shared_locks.mkdir()
        cfg_file = self.root / "aligned_config.toml"
        cfg_file.write_text(
            f"schema_version = 1\n"
            f'state_root = "{self.state_dir}"\n'
            f'evidence_root = "{self.evidence_dir}"\n'
            f'lock_root = "{self.lock_dir}"\n'
            f'[adapters.mock-npu]\n'
            f'[workspaces.ws]\n'
            f'source_root = "{self.source}"\n'
            f'adapters = ["mock-npu"]\n'
            f'[worker]\n'
            f'backend = "systemd"\n'
            f'max_concurrent = 1\n'
            f'python = "{PYTHON}"\n'
            f'[devices]\n'
            f'device_lock_root = "{shared_locks}"\n',
            encoding="utf-8",
        )
        cfg = from_mapping(
            {
                "schema_version": 1,
                "state_root": str(self.state_dir),
                "evidence_root": str(self.evidence_dir),
                "lock_root": str(self.lock_dir),
                "adapters": {"mock-npu": {}},
                "workspaces": {"ws": {"source_root": str(self.source), "adapters": ["mock-npu"]}},
                "worker": {"backend": "systemd", "max_concurrent": 1, "python": PYTHON},
                "devices": {"device_lock_root": str(shared_locks)},
            },
            path=cfg_file,
        )
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_CONFIG": str(cfg_file),
                "AGENT_GATES_ADAPTERS_ROOT": str(self.adapters_dir),
            },
            clear=False,
        ):
            os.environ.pop("AGENT_GATES_DEVICE_LOCK_ROOT", None)
            self.assertEqual(cli_mod._configured_device_lock_root(), shared_locks.resolve())

            script = self.pack / "scripts/gate.py"
            script.write_text("import json; print(json.dumps({'ok': True}))\n", encoding="utf-8")
            manifest = {
                "schemaVersion": 1, "id": "mock-npu", "version": "1",
                "files": {"scripts/gate.py": digest(script)},
                "permissions": {"sourceWrite": False, "hostExecution": True},
                "recipes": [{"id": "mock.run", "cwd": "source", "timeout": 30,
                             "argv": [PYTHON, "-I", "{pack}/scripts/gate.py"]}],
                "gates": [{"id": "mock-device", "recipeId": "mock.run",
                           "gateType": "deterministic-test",
                           "observationChecks": {"ok": True}}],
            }
            (self.pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            reg = Registry(self.adapters_dir)
            mgr = ExecutionManager(cfg, registry=reg, systemd=InlineFakeSystemd(None))
            status = mgr.submit(api.ExecutionRequest(
                workspace="ws", adapter="mock-npu", gates=["mock-device"], device_id="2",
            ))
            with ResourceLock("npu:2", shared_locks):
                with patch.dict(engine.DEVICE_ADAPTERS, {"mock-npu": "MOCK_NPU_DEVICE_ID"}, clear=False):
                    done = worker_mod.run_execution(
                        status.execution_id, store=mgr.store, config=cfg,
                    )
            self.assertEqual(done["gateStatus"], "BLOCKED_ENV")
            rec = mgr.evidence.read(done["runId"])
            self.assertIn("resource busy: npu:2", " ".join(rec["gates"][0]["failures"]))


if __name__ == "__main__":
    unittest.main()
