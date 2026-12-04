"""Offline acceptance & regression tests for M2 two-layer active device probe."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agent_gates import api_types as api
from agent_gates import config as cfg_mod
from agent_gates import device_probe, device_runtime, engine
from agent_gates import worker as worker_mod
from agent_gates.cli import main as cli_main
from agent_gates.config import from_mapping
from agent_gates.evidence import EvidenceStore
from agent_gates.execution import ExecutionManager
from agent_gates.failover import run_pool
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


def _write_exec(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_fake_smi(path: Path, *, models: dict[str, str] | None = None,
                   health: dict[str, str] | None = None,
                   busy: dict[str, list[tuple[int, str, int]]] | None = None,
                   trace_file: Path | None = None) -> Path:
    models = models or {"2": "Ascend950PR", "3": "Ascend950PR"}
    health = health or {"2": "OK", "3": "OK"}
    busy = busy or {}
    trace_code = (
        f"with open({str(trace_file)!r}, 'a', encoding='utf-8') as tf:\n"
        "    tf.write(' '.join(sys.argv[1:]) + '\\n')\n"
        if trace_file is not None
        else ""
    )
    script = (
        f"#!{PYTHON}\n"
        "import sys\n"
        f"{trace_code}"
        "args = sys.argv[1:]\n"
        f"models = {models!r}\n"
        f"health = {health!r}\n"
        f"busy = {busy!r}\n"
        "if args == ['info', '-m']:\n"
        "    print('NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name')\n"
        "    for dev, model in sorted(models.items(), key=lambda x: int(x[0])):\n"
        "        print(f'{dev}       80       0        {dev}            {model}')\n"
        "elif args[:3] == ['info', '-t', 'health']:\n"
        "    npu_id = args[4]\n"
        "    val = health.get(npu_id, 'OK')\n"
        "    print(f'Health Status : {val}')\n"
        "elif args[:3] == ['info', '-t', 'proc-mem']:\n"
        "    npu_id = args[4]\n"
        "    print(f'NPU ID : {npu_id}')\n"
        "    rows = busy.get(npu_id, [])\n"
        "    if not rows:\n"
        "        print('No process in device.')\n"
        "    else:\n"
        "        for pid, name, mem in rows:\n"
        "            print(f'Process id : {pid}  Process name : {name}  Process memory(MB) : {mem}')\n"
        "else:\n"
        "    print('OK')\n"
    )
    return _write_exec(path, script)


def _install_fake_torch_env(
    root: Path,
    *,
    available_devices: tuple[str, ...] = ("2", "3"),
    missing_torch_npu: bool = False,
    numerical_bad_devices: tuple[str, ...] = (),
    sleep_seconds_by_device: dict[str, float] | None = None,
    trace_file: Path | None = None,
    lock_check_path: Path | None = None,
    cann_override_visible: str | None = None,
    user_site_trap_dir: Path | None = None,
    with_pypto: bool = False,
) -> dict[str, Path]:
    """Create isolated fake CANN set_env.sh, conda.sh, conda python symlink, and fake torch/torch_npu."""
    env_dir = root / "conda_env"
    bin_dir = env_dir / "bin"
    site_dir = env_dir / "site_pkgs"
    bin_dir.mkdir(parents=True, exist_ok=True)
    site_dir.mkdir(parents=True, exist_ok=True)

    # Real python wrapper preserving isolated site_pkgs (and failing if PYTHONNOUSERSITE != 1 when trap present)
    real_py = bin_dir / "python3.12"
    trap_check = ""
    if user_site_trap_dir is not None:
        trap_check = (
            "if [ \"${PYTHONNOUSERSITE:-}\" != \"1\" ]; then\n"
            f"  export PYTHONPATH={str(user_site_trap_dir)!r}:${{PYTHONPATH:-}}\n"
            "fi\n"
        )
    real_py.write_text(
        "#!/usr/bin/env bash\n"
        f"{trap_check}"
        f"export PYTHONPATH={str(site_dir)!r}${{PYTHONPATH:+:$PYTHONPATH}}\n"
        f"exec {PYTHON} \"$@\"\n",
        encoding="utf-8",
    )
    real_py.chmod(0o755)
    # Leaf symlink python3 -> python3.12 (matches real conda/venv layout)
    py_link = bin_dir / "python3"
    py_link.symlink_to(real_py)

    ascend_home = root / "cann-9.3.0"
    ascend_home.mkdir(parents=True, exist_ok=True)
    (ascend_home / "version.info").write_text("Version=9.3.0.test\n", encoding="utf-8")
    cann_setup = ascend_home / "set_env.sh"
    override_line = (
        f"export ASCEND_RT_VISIBLE_DEVICES={cann_override_visible}\n"
        if cann_override_visible is not None
        else ""
    )
    cann_setup.write_text(
        f"export ASCEND_HOME_PATH={str(ascend_home)!r}\n"
        f"{override_line}",
        encoding="utf-8",
    )

    conda_sh = root / "conda.sh"
    conda_sh.write_text(
        "conda() {\n"
        "  if [ \"$1\" = \"activate\" ]; then\n"
        "    export CONDA_DEFAULT_ENV=\"$2\"\n"
        f"    export PATH={str(bin_dir)!r}:$PATH\n"
        "  fi\n"
        "}\n",
        encoding="utf-8",
    )

    # Lightweight pure-Python torch + torch_npu mock supporting vector FP32 & BF16 64x64 matmul
    (site_dir / "torch.py").write_text(
        "from __future__ import annotations\n"
        "import math, os, random\n"
        "__version__ = '2.13.0+cpu'\n"
        "float32 = 'float32'\n"
        "bfloat16 = 'bfloat16'\n"
        "class _Device:\n"
        "    def __init__(self, t, idx=0):\n"
        "        self.type = t\n"
        "        self.index = idx\n"
        "class _NoGrad:\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *a): return False\n"
        "def no_grad(): return _NoGrad()\n"
        "def manual_seed(s): random.seed(s)\n"
        "class Tensor:\n"
        "    def __init__(self, data, dtype='float32', dev='cpu'):\n"
        "        self._data = data\n"
        "        self.dtype = dtype\n"
        "        self.device = _Device(dev, 0)\n"
        "    def to(self, target):\n"
        "        t = str(target).split(':')[0]\n"
        "        return Tensor(self._copy(self._data), dtype=self.dtype, dev=t)\n"
        "    def cpu(self): return self.to('cpu')\n"
        "    def float(self): return Tensor(self._copy(self._data), dtype='float32', dev=self.device.type)\n"
        "    @staticmethod\n"
        "    def _copy(d):\n"
        "        return [list(r) if isinstance(r, list) else r for r in d]\n"
        "    def _op(self, other, fn):\n"
        "        if isinstance(other, Tensor):\n"
        "            return Tensor([fn(a, b) for a, b in zip(self._data, other._data)], dtype=self.dtype, dev=self.device.type)\n"
        "        return Tensor([fn(a, other) for a in self._data], dtype=self.dtype, dev=self.device.type)\n"
        "    def __add__(self, o):\n"
        "        val = self._op(o, lambda a, b: a + b)\n"
        "        bad = set(os.environ.get('MOCK_BAD_NUMERIC_DEVS', '').split(','))\n"
        "        if self.device.type == 'npu' and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') in bad:\n"
        "            val._data[0] = val._data[0] + 10.0\n"
        "        return val\n"
        "    def __sub__(self, o): return self._op(o, lambda a, b: [x - y for x, y in zip(a, b)] if isinstance(a, list) else a - b)\n"
        "    def __mul__(self, o): return self._op(o, lambda a, b: a * b)\n"
        "    def __gt__(self, o): return Tensor([a > o for a in self._flatten()], dtype='bool', dev='cpu')\n"
        "    def __getitem__(self, mask):\n"
        "        flat = self._flatten()\n"
        "        m = mask._flatten()\n"
        "        return Tensor([v for v, keep in zip(flat, m) if keep], dtype=self.dtype, dev='cpu')\n"
        "    def __truediv__(self, o): return Tensor([a / b for a, b in zip(self._flatten(), o._flatten())], dtype='float32', dev='cpu')\n"
        "    def _flatten(self):\n"
        "        out = []\n"
        "        for x in self._data:\n"
        "            if isinstance(x, list): out.extend(x)\n"
        "            else: out.append(x)\n"
        "        return out\n"
        "    def abs(self):\n"
        "        return Tensor([[abs(v) for v in r] if isinstance(r, list) else abs(r) for r in self._data], dtype=self.dtype, dev=self.device.type)\n"
        "    def max(self): return Tensor([max(self._flatten())], dtype='float32', dev='cpu')\n"
        "    def any(self): return any(bool(x) for x in self._flatten())\n"
        "    def item(self): return self._flatten()[0]\n"
        "def linspace(start, end, steps, dtype='float32'):\n"
        "    step = (end - start) / max(1, steps - 1)\n"
        "    return Tensor([start + i * step for i in range(steps)], dtype=dtype)\n"
        "def randn(shape, dtype='float32'):\n"
        "    r, c = shape\n"
        "    return Tensor([[round(random.uniform(-0.5, 0.5), 2) for _ in range(c)] for _ in range(r)], dtype=dtype)\n"
        "def matmul(a, b):\n"
        "    r, k, c = len(a._data), len(b._data), len(b._data[0])\n"
        "    out = [[sum(a._data[i][p] * b._data[p][j] for p in range(k)) for j in range(c)] for i in range(r)]\n"
        "    return Tensor(out, dtype=a.dtype, dev=a.device.type)\n"
        "def allclose(a, b, atol=1e-5, rtol=1e-5):\n"
        "    for x, y in zip(a._flatten(), b._flatten()):\n"
        "        if abs(x - y) > atol + rtol * abs(y):\n"
        "            return False\n"
        "    return True\n"
        "class _NpuNS:\n"
        "    def is_available(self): return False\n"
        "    def device_count(self): return 0\n"
        "    def set_device(self, i): pass\n"
        "    def synchronize(self): pass\n"
        "    def max_memory_allocated(self, i=0): return 0\n"
        "npu = _NpuNS()\n",
        encoding="utf-8",
    )

    if not missing_torch_npu:
        sleep_map = sleep_seconds_by_device or {}
        trace_snippet = (
            f"with open({str(trace_file)!r}, 'a', encoding='utf-8') as tf:\n"
            "    tf.write(json.dumps({'visible': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), 'nousersite': os.environ.get('PYTHONNOUSERSITE'), 'cann': os.environ.get('ASCEND_HOME_PATH'), 'conda': os.environ.get('CONDA_DEFAULT_ENV')}) + '\\n')\n"
            if trace_file is not None
            else ""
        )
        lock_snippet = (
            f"        p = {str(lock_check_path)!r}\n"
            "        fd = os.open(p, os.O_RDWR)\n"
            "        try:\n"
            "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "            raise RuntimeError('lease was NOT held during active probe!')\n"
            "        except BlockingIOError:\n"
            "            pass\n"
            "        finally:\n"
            "            os.close(fd)\n"
            if lock_check_path is not None
            else "        pass\n"
        )
        (site_dir / "torch_npu.py").write_text(
            "import fcntl, json, os, time, torch\n"
            "__version__ = '2.13.0.mock'\n"
            f"os.environ['MOCK_BAD_NUMERIC_DEVS'] = {','.join(numerical_bad_devices)!r}\n"
            f"_AVAIL = {set(available_devices)!r}\n"
            f"_SLEEPS = {sleep_map!r}\n"
            f"{trace_snippet}"
            "class _RealNpu:\n"
            "    def __init__(self):\n"
            "        self._mem = 0\n"
            "    def is_available(self):\n"
            "        vis = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '')\n"
            "        if vis in _SLEEPS:\n"
            "            time.sleep(_SLEEPS[vis])\n"
            "        return vis in _AVAIL\n"
            "    def device_count(self):\n"
            "        vis = [x for x in os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '').split(',') if x]\n"
            "        return len(vis) if self.is_available() else 0\n"
            "    def set_device(self, idx):\n"
            "        if idx != 0: raise RuntimeError(f'expected logical 0, got {idx}')\n"
            f"{lock_snippet}"
            "    def synchronize(self):\n"
            "        self._mem = 4096\n"
            "    def max_memory_allocated(self, idx=0):\n"
            "        return self._mem\n"
            "torch.npu = _RealNpu()\n",
            encoding="utf-8",
        )

    if with_pypto:
        (site_dir / "pypto.py").write_text(
            "__version__ = '0.99.0.mock'\n"
            "def run_vector_add_probe(*, logical_device_id=0, physical_device_id=None, bf16_gemm=False):\n"
            "    return {\n"
            "        'npuAvailable': True,\n"
            "        'deviceCount': 1,\n"
            "        'tensorOnDevice': True,\n"
            "        'vectorOk': True,\n"
            "        'bf16GemmEnabled': bool(bf16_gemm),\n"
            "        'bf16GemmOk': True if bf16_gemm else None,\n"
            "        'synchronizeOk': True,\n"
            "        'deviceMemoryAllocated': 8192,\n"
            "        'numericalOk': True,\n"
            "        'fp32MaxAbsError': 0.0,\n"
            "        'fp32MaxRelError': 0.0,\n"
            "    }\n",
            encoding="utf-8",
        )

    return {
        "python": py_link,
        "cann_setup": cann_setup,
        "conda_sh": conda_sh,
        "conda_env": "mock-npu-env",
        "site_dir": site_dir,
    }


class HelperUnitTests(unittest.TestCase):
    def test_wchan_supports_driver_wait_and_mapping_device_model(self):
        self.assertFalse(device_runtime.wchan_supports_driver_wait(None))
        self.assertFalse(device_runtime.wchan_supports_driver_wait(""))
        self.assertFalse(device_runtime.wchan_supports_driver_wait("do_wait"))
        self.assertTrue(device_runtime.wchan_supports_driver_wait("devdrv_sync_non_tran"))
        self.assertTrue(device_runtime.wchan_supports_driver_wait("ascend_wq"))

        sample = (
            "NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name\n"
            "2       84       0        2            Ascend950PR\n"
            "3       85       0        3            Ascend950DT\n"
        )
        npu_id, err = device_runtime.npu_id_from_mapping(sample, "2")
        self.assertEqual((npu_id, err), (2, None))
        uid, model, err2 = device_runtime.npu_mapping_from_output(sample, "3")
        self.assertEqual((uid, model, err2), (3, "Ascend950DT", None))

        with tempfile.TemporaryDirectory() as td:
            smi = _make_fake_smi(Path(td) / "smi", models={"2": "Ascend950PR"})
            with patch.dict(os.environ, {"AGENT_GATES_SMI_COMMAND": str(smi)}, clear=False):
                res = device_runtime.probe_npu_mapping("2", 5.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["npuId"], 2)
        self.assertEqual(res["deviceModel"], "Ascend950PR")

    def test_config_probe_schema_digest_compat_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "state").mkdir()
            (root / "evidence").mkdir()
            (root / "source").mkdir()
            env_paths = _install_fake_torch_env(root)
            base_map = {
                "schema_version": 1,
                "state_root": str(root / "state"),
                "evidence_root": str(root / "evidence"),
                "adapters": {"ail-npu": {}},
                "workspaces": {"ail": {"source_root": str(root / "source"), "adapters": ["ail-npu"]}},
                "worker": {"backend": "systemd", "max_concurrent": 1, "python": PYTHON},
            }
            cfg_plain = from_mapping(base_map, path=root / "c1.toml")

            disabled_map = {
                **base_map,
                "devices": {"probe": {"enabled": False, "timeout_seconds": 25}},
            }
            cfg_disabled = from_mapping(disabled_map, path=root / "c2.toml")
            self.assertEqual(cfg_plain.config_digest, cfg_disabled.config_digest)
            self.assertFalse(cfg_disabled.effective_probe("ail-npu").enabled)

            enabled_map = {
                **base_map,
                "devices": {
                    "probe": {
                        "enabled": True,
                        "type": "torch-npu",
                        "cann_setup": str(env_paths["cann_setup"]),
                        "conda_sh": str(env_paths["conda_sh"]),
                        "conda_env": env_paths["conda_env"],
                        "python": str(env_paths["python"]),
                        "timeout_seconds": 30,
                        "bf16_gemm": True,
                    }
                },
            }
            cfg_enabled = from_mapping(enabled_map, path=root / "c3.toml")
            self.assertNotEqual(cfg_plain.config_digest, cfg_enabled.config_digest)
            eff = cfg_enabled.effective_probe("ail-npu")
            self.assertTrue(eff.enabled)
            self.assertTrue(eff.bf16_gemm)
            self.assertEqual(eff.python, env_paths["python"])

            # Fail-closed when enabled without python / cann_setup
            bad_map = {**base_map, "devices": {"probe": {"enabled": True}}}
            with self.assertRaises(cfg_mod.ConfigError) as caught:
                from_mapping(bad_map, path=root / "bad.toml")
            self.assertEqual(caught.exception.field, "devices.probe.python")

            # Invalid type, bool timeout, out-of-range timeout, conda_sh without conda_env, symlinked cann_setup
            for bad_probe, expected_field in (
                ({"type": "unknown"}, "devices.probe.type"),
                ({"timeout_seconds": True}, "devices.probe.timeout_seconds"),
                ({"timeout_seconds": 0}, "devices.probe.timeout_seconds"),
                ({"timeout_seconds": 301}, "devices.probe.timeout_seconds"),
                ({"conda_sh": str(env_paths["conda_sh"])}, "devices.probe.conda_env"),
            ):
                with self.assertRaises(cfg_mod.ConfigError) as c_err:
                    from_mapping({**base_map, "devices": {"probe": bad_probe}}, path=root / "bad2.toml")
                self.assertEqual(c_err.exception.field, expected_field)

            cann_link = root / "cann_link.sh"
            cann_link.symlink_to(env_paths["cann_setup"])
            with self.assertRaises(cfg_mod.ConfigError) as c_link:
                from_mapping(
                    {**base_map, "devices": {"probe": {"enabled": True, "python": str(env_paths["python"]), "cann_setup": str(cann_link)}}},
                    path=root / "bad3.toml",
                )
            self.assertEqual(c_link.exception.field, "devices.probe.cann_setup")

            # [devices.probe] + [adapters.<id>.probe] override merge
            merged_map = {
                **base_map,
                "devices": {
                    "probe": {
                        "enabled": False,
                        "cann_setup": str(env_paths["cann_setup"]),
                        "conda_sh": str(env_paths["conda_sh"]),
                        "conda_env": env_paths["conda_env"],
                        "python": str(env_paths["python"]),
                        "timeout_seconds": 25,
                        "bf16_gemm": False,
                    }
                },
                "adapters": {
                    "ail-npu": {
                        "probe": {
                            "enabled": True,
                            "timeout_seconds": 12,
                            "bf16_gemm": True,
                        }
                    }
                },
            }
            cfg_merged = from_mapping(merged_map, path=root / "merged.toml")
            eff_merged = cfg_merged.effective_probe("ail-npu")
            self.assertTrue(eff_merged.enabled)
            self.assertEqual(eff_merged.timeout_seconds, 12.0)
            self.assertTrue(eff_merged.bf16_gemm)
            self.assertEqual(eff_merged.cann_setup, env_paths["cann_setup"])

    def test_ail_host_gate_preserves_active_probe_timeout_failover_cause(self):
        import importlib.util
        gate_path = Path(__file__).resolve().parents[1] / "agent_gates/adapters/ail-npu/scripts/ail_host_gate.py"
        spec = importlib.util.spec_from_file_location("ail_host_gate_m2_test", gate_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        exc = device_runtime.DeviceRuntimeError(
            "active device probe timed out",
            category="infra",
            failover_cause="active_probe_timeout",
        )
        self.assertEqual(mod._classify_device_runtime_cause(exc), "active_probe_timeout")


class ActiveProbeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "model.py").write_text("x = 1\n", encoding="utf-8")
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

    def _build_env(
        self,
        *,
        gate_code: str,
        windowed: bool = True,
        probe_cfg: dict | None = None,
        smi_path: Path | None = None,
        ws_devices: dict | None = None,
        global_devices: dict | None = None,
        extra_recipes: list[dict] | None = None,
        extra_gates: list[dict] | None = None,
    ) -> tuple[ExecutionManager, cfg_mod.Config]:
        script = self.pack / "scripts/gate.py"
        script.write_text(gate_code, encoding="utf-8")
        recipe = {
            "id": "mock.device",
            "cwd": "source",
            "timeout": 30,
            "blockedExitCodes": [75],
            "argv": [PYTHON, "-I", "{pack}/scripts/gate.py"],
        }
        if windowed:
            recipe["deviceWindow"] = {"waitSeconds": 2.0}
        recipes = [recipe, *(extra_recipes or [])]
        gates = [
            {
                "id": "mock-device",
                "recipeId": "mock.device",
                "gateType": "deterministic-test",
                "observationChecks": {"exitCodeZero": True},
            },
            *(extra_gates or []),
        ]
        manifest = {
            "schemaVersion": 1,
            "id": "mock-npu",
            "version": "1",
            "files": {"scripts/gate.py": digest(script)},
            "permissions": {"sourceWrite": False, "hostExecution": True},
            "recipes": recipes,
            "gates": gates,
        }
        (self.pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        ws_cfg = {"source_root": str(self.source), "adapters": ["mock-npu"]}
        if ws_devices:
            ws_cfg.update(ws_devices)
        devices_cfg = dict(global_devices or {})
        devices_cfg["device_lock_root"] = str(self.device_lock_dir)
        if smi_path is not None:
            devices_cfg["smi_command"] = str(smi_path)
        adapter_cfg = {}
        if probe_cfg is not None:
            adapter_cfg["probe"] = probe_cfg
        body = {
            "schema_version": 1,
            "state_root": str(self.state_dir),
            "evidence_root": str(self.evidence_dir),
            "lock_root": str(self.lock_dir),
            "adapters": {"mock-npu": adapter_cfg},
            "workspaces": {"ws": ws_cfg},
            "worker": {"backend": "systemd", "max_concurrent": 2, "python": PYTHON},
            "devices": devices_cfg,
        }
        cfg = from_mapping(body, path=self.root / "config.toml")
        registry = Registry(self.adapters_dir)
        holder: dict[str, ExecutionManager] = {}

        def _run_inline(execution_id: str) -> None:
            mgr = holder["mgr"]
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

        manager = ExecutionManager(cfg, registry=registry, systemd=InlineFakeSystemd(_run_inline))
        holder["mgr"] = manager
        return manager, cfg

    @staticmethod
    def _windowed_gate_code(extra_body: str = "") -> str:
        repo_root = str(Path(__file__).resolve().parents[1])
        return (
            "import json, os, sys\n"
            f"sys.path.insert(0, {repo_root!r})\n"
            "from agent_gates import device_runtime\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "try:\n"
            "    with device_runtime.open_device_window(dev, wait_seconds=1.0) as fin:\n"
            f"        {extra_body}\n"
            "        _, win = fin()\n"
            "    print(json.dumps({'device': dev, 'deviceWindow': win}))\n"
            "except device_runtime.DeviceRuntimeError as exc:\n"
            "    print(json.dumps({'error': str(exc), 'errorCategory': exc.category,\n"
            "                      'deviceOccupancy': exc.occupancy,\n"
            "                      'failoverCause': getattr(exc, 'failover_cause', None)}))\n"
            "    raise SystemExit(75)\n"
        )

    def test_scenario_1_and_2_torch_npu_probe_bf16_pypto_and_evidence_verify(self):
        trace = self.root / "probe_trace.jsonl"
        # Trap ~/.local shadowing to verify PYTHONNOUSERSITE=1 + -s prevents shadowing
        trap_site = self.root / "user_site_trap"
        trap_site.mkdir()
        (trap_site / "torch.py").write_text("raise RuntimeError('user site leaked!')\n", encoding="utf-8")
        env_paths = _install_fake_torch_env(
            self.root,
            available_devices=("2",),
            trace_file=trace,
            cann_override_visible="99",
            user_site_trap_dir=trap_site,
            with_pypto=True,
        )
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR"})
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            windowed=True,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "type": "torch-npu",
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
                "timeout_seconds": 15,
                "bf16_gemm": True,
            },
        )
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"], verify=True)
        self.assertEqual(res["status"], "PASS", res)
        self.assertTrue(res["verification"]["satisfied"])
        receipt = manager.evidence.read(res["runId"])
        ap = receipt["activeDeviceProbe"]
        self.assertEqual(ap["status"], "PASS")
        self.assertEqual(ap["probeType"], "torch-npu")
        self.assertEqual(ap["physicalDeviceId"], "2")
        self.assertEqual(ap["logicalDeviceId"], 0)
        self.assertEqual(ap["deviceModel"], "Ascend950PR")
        self.assertEqual(ap["cannVersion"], "9.3.0.test")
        self.assertEqual(ap["torchVersion"], "2.13.0+cpu")
        self.assertEqual(ap["torchNpuVersion"], "2.13.0.mock")
        self.assertTrue(ap["lease"]["reusedForGate"])
        self.assertTrue(ap["lease"]["heldAcrossGate"])
        self.assertTrue(ap["compute"]["npuAvailable"])
        self.assertEqual(ap["compute"]["deviceCount"], 1)
        self.assertTrue(ap["compute"]["tensorOnDevice"])
        self.assertTrue(ap["compute"]["vectorOk"])
        self.assertTrue(ap["compute"]["bf16GemmEnabled"])
        self.assertTrue(ap["compute"]["bf16GemmOk"])
        self.assertTrue(ap["compute"]["synchronizeOk"])
        self.assertTrue(ap["compute"]["numericalOk"])
        self.assertGreater(ap["compute"]["deviceMemoryAllocated"], 0)

        # Scenario 2: post-init ASCEND_RT_VISIBLE_DEVICES=2 overrode cann_setup's 99
        traces = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["visible"], "2")
        self.assertEqual(traces[0]["nousersite"], "1")
        self.assertEqual(traces[0]["conda"], env_paths["conda_env"])

        # EvidenceStore.verify detects tampering of probe stdout.log
        verified_ok = manager.evidence.verify(res["runId"], registry=manager.registry)
        self.assertEqual(verified_ok["status"], "PASS")
        stdout_log = Path(ap["logs"]["stdout"]["path"])
        stdout_log.write_text("tampered\n", encoding="utf-8")
        verified_bad = manager.evidence.verify(res["runId"], registry=manager.registry)
        self.assertEqual(verified_bad["status"], "INVALID_EVIDENCE")

        # Optional type = "pypto" check
        mgr_pypto, _ = self._build_env(
            gate_code="import json; print(json.dumps({'ok': True}))\n",
            windowed=False,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "type": "pypto",
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
                "timeout_seconds": 15,
            },
        )
        res_pypto = run_pool(mgr_pypto, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res_pypto["status"], "PASS", res_pypto)
        self.assertEqual(res_pypto["activeDeviceProbe"]["probeType"], "pypto")

    def test_scenario_3_unauthorized_cards_never_probed(self):
        smi_trace = self.root / "smi_trace.log"
        probe_trace = self.root / "probe_trace.jsonl"
        env_paths = _install_fake_torch_env(self.root, trace_file=probe_trace)
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR"}, trace_file=smi_trace)
        manager, cfg = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            global_devices={"default_npu_device": 1},
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "python": str(env_paths["python"]),
            },
        )
        for bad_pool in (["0"], ["1"], ["0", "2"]):
            with self.assertRaises(api.APIError) as caught:
                run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"], device_pool=bad_pool)
            self.assertIs(caught.exception.code, api.ErrorCode.DEVICE_NOT_AUTHORIZED)
            with self.assertRaises(api.APIError) as caught_cli:
                device_probe.probe_devices(config=cfg, workspace_id="ws", adapter_id="mock-npu", device_pool=bad_pool, active=True)
            self.assertIs(caught_cli.exception.code, api.ErrorCode.DEVICE_NOT_AUTHORIZED)
        self.assertFalse(smi_trace.exists())
        self.assertFalse(probe_trace.exists())

    def test_scenario_4_passive_pass_active_fail_switches_card(self):
        env_paths = _install_fake_torch_env(self.root, available_devices=("3",))
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR", "3": "Ascend950PR"})
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"], verify=True)
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["selectedDeviceId"], "3")
        self.assertEqual(len(res["attempts"]), 2)
        self.assertEqual(res["attempts"][0]["deviceId"], "2")
        self.assertEqual(res["attempts"][0]["passiveProbe"]["status"], "PASS")
        self.assertEqual(res["attempts"][0]["activeDeviceProbe"]["status"], "BLOCKED_ENV")
        self.assertEqual(res["attempts"][0]["classification"], "device_unavailable")
        self.assertEqual(res["attempts"][1]["deviceId"], "3")
        self.assertEqual(res["attempts"][1]["classification"], "pass")

    def test_scenario_5_missing_probe_env_stops_immediately_without_looping(self):
        env_paths = _install_fake_torch_env(self.root, missing_torch_npu=True)
        smi_trace = self.root / "smi_trace.log"
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR", "3": "Ascend950PR"}, trace_file=smi_trace)
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        # Runtime torch_npu missing -> stops after Card 2, never probes Card 3
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res["status"], "BLOCKED_ENV")
        self.assertFalse(res["exhausted"])
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(res["attempts"][0]["deviceId"], "2")
        self.assertEqual(res["attempts"][0]["classification"], "probe_env_error")

        # Static cann_setup deleted -> pre-flight fails closed with CONFIG_INVALID (0 attempts)
        env_paths["cann_setup"].unlink()
        with self.assertRaises(api.APIError) as caught:
            run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertIs(caught.exception.code, api.ErrorCode.CONFIG_INVALID)

    def test_scenario_6_probe_timeout_cleanup_and_quarantine(self):
        # Part A: reapable timeout on Card 2 cleans only probe group & fails over to Card 3;
        # unrelated background process stays alive.
        env_paths = _install_fake_torch_env(
            self.root,
            available_devices=("2", "3"),
            sleep_seconds_by_device={"2": 10.0},
        )
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR", "3": "Ascend950PR"})
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
                "timeout_seconds": 1,
            },
        )
        unrelated = subprocess.Popen(["/bin/sleep", "20"], start_new_session=True)
        try:
            res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
            self.assertEqual(res["status"], "PASS", res)
            self.assertEqual(res["selectedDeviceId"], "3")
            att0 = res["attempts"][0]
            self.assertEqual(att0["classification"], "active_probe_timeout")
            self.assertTrue(att0["activeDeviceProbe"]["timedOut"])
            self.assertTrue(att0["activeDeviceProbe"]["cleanup"]["sigtermSent"])
            self.assertTrue(att0["activeDeviceProbe"]["cleanup"]["reaped"])
            self.assertGreaterEqual(att0["activeDeviceProbe"]["elapsedSeconds"], 0.8)
            self.assertIsNone(unrelated.poll(), "unrelated process must not be killed")
        finally:
            unrelated.kill()
            unrelated.wait(timeout=5)

        # Part B: unreapable probe timeout writes .quarantine.json and L0 blocks Card 2 afterwards
        stuck_proc = subprocess.Popen(["/bin/sleep", "20"], start_new_session=True)
        try:
            lease_2 = lock_path("npu:2", self.device_lock_dir)
            real_popen = subprocess.Popen

            class _FakeUnreapable:
                def __init__(self, real_proc):
                    self._real = real_proc
                    self.pid = real_proc.pid
                    self.returncode = None
                    self.stdout = real_proc.stdout
                    self.stderr = real_proc.stderr

                def communicate(self, timeout=None):
                    raise subprocess.TimeoutExpired("probe", timeout or 1)

            probe_cfg = cfg_mod.ProbeConfig(
                enabled=True,
                probe_type="torch-npu",
                cann_setup=env_paths["cann_setup"],
                python=env_paths["python"],
                timeout_seconds=1.0,
            )
            with patch("agent_gates.device_probe.subprocess.Popen", return_value=_FakeUnreapable(stuck_proc)), \
                 patch("agent_gates.device_probe.os.killpg", return_value=None):
                out = device_probe.run_active_probe(
                    "2",
                    probe_config=probe_cfg,
                    lease_info={"resource": "npu:2", "path": str(lease_2), "reusedForGate": True, "heldAcrossGate": True},
                    artifacts_dir=self.root / "unreap_art",
                )
            self.assertEqual(out["failureClassification"], "active_probe_timeout")
            self.assertTrue(out["unreaped"])
            self.assertTrue(out["cleanup"]["quarantineWritten"])
            self.assertTrue(Path(out["cleanup"]["quarantinePath"]).is_file())
            l0 = device_probe.run_passive_probe("2", device_lock_root=self.device_lock_dir)
            self.assertFalse(l0["ok"])
            self.assertEqual(l0["classification"], "device_quarantined")
        finally:
            stuck_proc.kill()
            stuck_proc.wait(timeout=5)

    def test_scenario_7_single_lease_held_continuously_across_probe_and_gate(self):
        lease_2 = lock_path("npu:2", self.device_lock_dir)
        # During L1 probe (via lock_check_path) AND inside Gate body, flock LOCK_NB must fail!
        env_paths = _install_fake_torch_env(self.root, available_devices=("2",), lock_check_path=lease_2)
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR"})

        gate_body = (
            "import fcntl as _f\n"
            f"        _fd = os.open({str(lease_2)!r}, os.O_RDWR)\n"
            "        try:\n"
            "            _f.flock(_fd, _f.LOCK_EX | _f.LOCK_NB)\n"
            "            raise AssertionError('lease was NOT held during gate!')\n"
            "        except BlockingIOError:\n"
            "            pass\n"
            "        finally:\n"
            "            os.close(_fd)"
        )
        # 1. Windowed mode (open_device_window)
        mgr_win, _ = self._build_env(
            gate_code=self._windowed_gate_code(gate_body),
            windowed=True,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        res_win = run_pool(mgr_win, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res_win["status"], "PASS", res_win)
        rec_win = mgr_win.evidence.read(res_win["runId"])
        win = rec_win["gates"][0]["deviceWindow"]
        ap = rec_win["activeDeviceProbe"]
        self.assertLessEqual(win["startedAt"], ap["startedAt"])
        self.assertLessEqual(ap["finishedAt"], win["releasedAt"])
        self.assertEqual(ap["lease"]["path"], win["path"])
        self.assertTrue(ap["lease"]["reusedForGate"])
        self.assertTrue(ap["lease"]["heldAcrossGate"])

        # 2. Whole-recipe mode (Engine.run)
        whole_code = (
            "import fcntl, json, os\n"
            f"fd = os.open({str(lease_2)!r}, os.O_RDWR)\n"
            "try:\n"
            "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "    raise AssertionError('whole-recipe lease was NOT held!')\n"
            "except BlockingIOError:\n"
            "    pass\n"
            "finally:\n"
            "    os.close(fd)\n"
            "print(json.dumps({'ok': True}))\n"
        )
        mgr_whole, _ = self._build_env(
            gate_code=whole_code,
            windowed=False,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        res_whole = run_pool(mgr_whole, workspace="ws", adapter="mock-npu", gates=["mock-device"], verify=True)
        self.assertEqual(res_whole["status"], "PASS", res_whole)
        rec_whole = mgr_whole.evidence.read(res_whole["runId"])
        self.assertTrue(rec_whole["activeDeviceProbe"]["lease"]["reusedForGate"])
        self.assertTrue(rec_whole["activeDeviceProbe"]["lease"]["heldAcrossGate"])
        with ResourceLock("npu:2", self.device_lock_dir):
            pass

    def test_scenario_8_cpu_and_build_gates_never_run_active_or_passive_probes(self):
        smi_trace = self.root / "smi_trace.log"
        probe_trace = self.root / "probe_trace.jsonl"
        env_paths = _install_fake_torch_env(self.root, trace_file=probe_trace)
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR"}, trace_file=smi_trace)
        cpu_script = self.pack / "scripts/cpu_gate.py"
        cpu_script.write_text("import json; print(json.dumps({'ok': True}))\n", encoding="utf-8")

        # Build manager with an extra device="none" cpu gate
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "python": str(env_paths["python"]),
            },
            extra_recipes=[{
                "id": "mock.cpu",
                "cwd": "source",
                "timeout": 30,
                "device": "none",
                "argv": [PYTHON, "-I", "{pack}/scripts/cpu_gate.py"],
            }],
            extra_gates=[{
                "id": "mock-cpu",
                "recipeId": "mock.cpu",
                "gateType": "deterministic-test",
                "observationChecks": {"exitCodeZero": True},
            }],
        )
        # Re-hash manifest including scripts/cpu_gate.py
        manifest = json.loads((self.pack / "manifest.json").read_text(encoding="utf-8"))
        manifest["files"]["scripts/cpu_gate.py"] = digest(cpu_script)
        (self.pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-cpu"], verify=True)
        self.assertEqual(res["status"], "PASS", res)
        rec = manager.evidence.read(res["runId"])
        self.assertNotIn("authorizedDeviceId", rec)
        self.assertNotIn("activeDeviceProbe", rec)
        self.assertFalse(smi_trace.exists())
        self.assertFalse(probe_trace.exists())

    def test_scenario_9_probe_pass_kernel_fail_returns_fail(self):
        env_paths = _install_fake_torch_env(self.root, available_devices=("2", "3"))
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR", "3": "Ascend950PR"})
        fail_code = (
            "import json, os, sys\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
            "from agent_gates import device_runtime\n"
            "dev = os.environ['MOCK_NPU_DEVICE_ID']\n"
            "with device_runtime.open_device_window(dev, wait_seconds=1.0) as fin:\n"
            "    _, win = fin()\n"
            "print(json.dumps({'numericalOk': False, 'testsFailed': 1, 'deviceWindow': win}))\n"
            "raise SystemExit(1)\n"
        )
        manager, _ = self._build_env(
            gate_code=fail_code,
            windowed=True,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res["status"], "FAIL", res)
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(res["attempts"][0]["classification"], "fail")
        rec = manager.evidence.read(res["runId"])
        self.assertEqual(rec["activeDeviceProbe"]["status"], "PASS")
        self.assertEqual(rec["status"], "FAIL")
        ver = manager.evidence.verify(res["runId"], registry=manager.registry)
        self.assertEqual(ver["status"], "FAIL")
        self.assertFalse(ver["valid"])

    def test_scenario_10_all_devices_unavailable_returns_blocked_env_with_evidence(self):
        env_paths = _install_fake_torch_env(
            self.root,
            available_devices=("3",),
            numerical_bad_devices=("3",),
        )
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR", "3": "Ascend950PR"})
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res["status"], "BLOCKED_ENV", res)
        self.assertTrue(res["exhausted"])
        self.assertEqual([a["deviceId"] for a in res["attempts"]], ["2", "3"])
        self.assertEqual(res["attempts"][0]["classification"], "device_unavailable")
        self.assertEqual(res["attempts"][1]["classification"], "device_error")
        for att in res["attempts"]:
            self.assertTrue(Path(att["receiptPath"]).is_file())
            self.assertTrue(Path(att["activeDeviceProbe"]["logs"]["report"]["path"]).is_file())

    def test_scenario_11_cancel_and_deadline_stop_subsequent_probes(self):
        probe_trace = self.root / "probe_trace.jsonl"
        env_paths = _install_fake_torch_env(self.root, available_devices=("3",), trace_file=probe_trace)
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR", "3": "Ascend950PR"})
        manager, _ = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )

        class _Clock:
            def __init__(self):
                self.calls = 0

            def monotonic(self):
                self.calls += 1
                # 1: deadline=10.0; 2: pre-attempt 0 remaining=9.0; 3: post-L0 remaining=8.0; 4: pre-attempt 1 -> expired!
                return 0.0 if self.calls == 1 else (1.0 if self.calls <= 3 else 20.0)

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
        self.assertEqual(len(res["attempts"]), 1)
        traces = [json.loads(line) for line in probe_trace.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([t["visible"] for t in traces], ["2"])

        # Manual cancel (KeyboardInterrupt) stops without touching Card 3
        probe_trace.unlink(missing_ok=True)
        manager.systemd.runner = None
        with patch.object(manager, "wait", side_effect=KeyboardInterrupt("ctrl-c")):
            res_cancel = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"])
        self.assertEqual(res_cancel["status"], "CANCELLED")
        self.assertEqual(len(manager.systemd.started), 2)  # +1 only (Card 2)
        self.assertEqual(len(manager.systemd.stopped), 1)

    def test_scenario_12_unconfigured_adapter_keeps_legacy_behavior(self):
        smi_trace = self.root / "smi_trace.log"
        smi = _make_fake_smi(self.root / "fake-smi", trace_file=smi_trace)
        manager, cfg = self._build_env(
            gate_code="import json; print(json.dumps({'ok': True}))\n",
            windowed=False,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg=None,
        )
        self.assertFalse(cfg.effective_probe("mock-npu").enabled)
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"], verify=True)
        self.assertEqual(res["status"], "PASS", res)
        rec = manager.evidence.read(res["runId"])
        self.assertNotIn("activeDeviceProbe", rec)
        self.assertFalse(smi_trace.exists())

    def test_cli_probe_devices_passive_and_active_and_doctor_readonly(self):
        probe_trace = self.root / "probe_trace.jsonl"
        env_paths = _install_fake_torch_env(self.root, available_devices=("2",), trace_file=probe_trace)
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR"})
        manager, cfg = self._build_env(
            gate_code=self._windowed_gate_code(),
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        from io import StringIO
        with patch("agent_gates.cli.ExecutionManager", return_value=manager):
            # 1. Passive default (0 L1 probes)
            buf_p = StringIO()
            with patch("sys.stdout", buf_p):
                rc_p = cli_main(["probe-devices", "--workspace", "ws", "--adapter", "mock-npu", "--json"])
            self.assertEqual(rc_p, 0, buf_p.getvalue())
            p_out = json.loads(buf_p.getvalue())
            self.assertEqual(p_out["mode"], "passive")
            self.assertEqual(p_out["devices"][0]["passiveProbe"]["deviceModel"], "Ascend950PR")
            self.assertIsNone(p_out["devices"][0]["activeDeviceProbe"])
            self.assertFalse(probe_trace.exists())

            # 1.5. doctor remains strictly read-only (0 L1 active probes)
            cfg_file = self.root / "doctor_cfg.toml"
            cfg_file.write_text(
                f"schema_version = 1\n"
                f'state_root = "{self.state_dir}"\n'
                f'evidence_root = "{self.evidence_dir}"\n'
                f'lock_root = "{self.lock_dir}"\n'
                f'[adapters.mock-npu.probe]\n'
                f'enabled = true\n'
                f'cann_setup = "{env_paths["cann_setup"]}"\n'
                f'python = "{env_paths["python"]}"\n'
                f'[workspaces.ws]\n'
                f'source_root = "{self.source}"\n'
                f'adapters = ["mock-npu"]\n'
                f'allowed_npu_devices = [2]\n'
                f'default_npu_device = 2\n'
                f'[worker]\n'
                f'backend = "systemd"\n'
                f'max_concurrent = 1\n'
                f'python = "{PYTHON}"\n',
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "AGENT_GATES_CONFIG": str(cfg_file),
                    "AGENT_GATES_ADAPTERS_ROOT": str(self.adapters_dir),
                },
                clear=False,
            ):
                doc_eng = engine.Engine(
                    registry=manager.registry,
                    store=manager.evidence,
                    lock_root=self.lock_dir,
                    device_lock_root=self.device_lock_dir,
                )
                doc_res = doc_eng.doctor("mock-npu", self.source, device_id="2")
                self.assertEqual(doc_res["status"], "BLOCKED_ENV")  # no configCheck on mock-npu, read-only
            self.assertFalse(probe_trace.exists())

            # 2. Active probe with --active acquires and releases lease cleanly
            buf_a = StringIO()
            with patch("sys.stdout", buf_a):
                rc_a = cli_main([
                    "probe-devices", "--workspace", "ws", "--adapter", "mock-npu",
                    "--active", "--timeout", "15", "--json",
                ])
            self.assertEqual(rc_a, 0, buf_a.getvalue())
            a_out = json.loads(buf_a.getvalue())
            self.assertEqual(a_out["mode"], "active")
            self.assertEqual(a_out["availableDevices"], ["2"])
            self.assertEqual(a_out["devices"][0]["activeDeviceProbe"]["status"], "PASS")
            self.assertFalse(a_out["devices"][0]["activeDeviceProbe"]["lease"]["reusedForGate"])
            with ResourceLock("npu:2", self.device_lock_dir):
                pass
            self.assertTrue(probe_trace.exists())

            # 3. Unauthorized Card 0 rejected with exit 2
            buf_u = StringIO()
            with patch("sys.stdout", buf_u):
                rc_u = cli_main([
                    "probe-devices", "--workspace", "ws", "--adapter", "mock-npu",
                    "--device-pool", "0", "--active", "--json",
                ])
            self.assertEqual(rc_u, 2)
            self.assertEqual(json.loads(buf_u.getvalue())["code"], "DEVICE_NOT_AUTHORIZED")

        # 4. --active fails closed when probe is disabled
        mgr_dis, _ = self._build_env(
            gate_code="import json; print(json.dumps({'ok': True}))\n",
            windowed=False,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg=None,
        )
        with patch("agent_gates.cli.ExecutionManager", return_value=mgr_dis):
            buf_d = StringIO()
            with patch("sys.stdout", buf_d):
                rc_d = cli_main([
                    "probe-devices", "--workspace", "ws", "--adapter", "mock-npu",
                    "--active", "--json",
                ])
            self.assertEqual(rc_d, 2)
            self.assertEqual(json.loads(buf_d.getvalue())["code"], "CONFIG_INVALID")

    def test_l0_passive_probe_fails_closed_on_hard_fatal_without_proc_mem_or_bare_info(self):
        self.assertEqual(device_runtime.health_kind("Alarm"), "alarm")
        self.assertEqual(device_runtime.health_kind("Warning"), "warning")
        self.assertEqual(device_runtime.health_kind("ERROR"), "fatal")

        smi_trace = self.root / "fatal_smi_trace.log"
        smi = _make_fake_smi(
            self.root / "fake-fatal-smi",
            models={"2": "Ascend950PR"},
            health={"2": "ERROR"},
            trace_file=smi_trace,
        )
        manager, cfg = self._build_env(
            gate_code="import json; print(json.dumps({'ok': True}))\n",
            windowed=False,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg=None,
        )
        with patch.object(device_probe, "run_active_probe") as mock_active:
            l0 = device_probe.run_passive_probe(
                "2",
                workspace_id="ws",
                config=cfg,
                device_lock_root=self.device_lock_dir,
                allow_alarm_for_active=True,
            )
        self.assertFalse(l0["ok"])
        self.assertEqual(l0["status"], "BLOCKED_ENV")
        self.assertEqual(l0["classification"], "device_error")
        self.assertEqual(l0["health"], "ERROR")
        self.assertEqual(l0["healthKind"], "fatal")
        self.assertFalse(l0["requiresActiveProbe"])
        self.assertTrue(l0["retryable"])
        mock_active.assert_not_called()
        calls = smi_trace.read_text(encoding="utf-8").splitlines()
        self.assertEqual(calls, ["info -m", "info -t health -i 2"])
        self.assertFalse(any("proc-mem" in c or c == "info" for c in calls))

    def test_alarm_requires_active_probe_and_run_pool_selects_working_card(self):
        from io import StringIO

        smi_trace = self.root / "alarm_smi_trace.log"
        smi = _make_fake_smi(
            self.root / "fake-alarm-smi",
            models={"2": "Ascend950PR", "3": "Ascend950PR"},
            health={
                "2": "Alarm\n\tError Code                     : 8C4BA00C",
                "3": "Alarm\n\tError Code                     : 8C4BA00C",
            },
            trace_file=smi_trace,
        )
        env_paths = _install_fake_torch_env(
            self.root,
            available_devices=("2", "3"),
            numerical_bad_devices=("2",),
        )
        manager, cfg = self._build_env(
            gate_code="import json; print(json.dumps({'ok': True}))\n",
            windowed=False,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2, 3], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )

        # 1. Passive-only L0 fails closed on Alarm, flagging requiresActiveProbe=True
        l0_passive = device_probe.run_passive_probe(
            "2",
            workspace_id="ws",
            config=cfg,
            device_lock_root=self.device_lock_dir,
            allow_alarm_for_active=False,
        )
        self.assertFalse(l0_passive["ok"])
        self.assertEqual(l0_passive["status"], "BLOCKED_ENV")
        self.assertEqual(l0_passive["classification"], "alarm_requires_active_probe")
        self.assertTrue(l0_passive["requiresActiveProbe"])
        self.assertTrue(l0_passive["retryable"])

        # 2. Passive-only probe-devices blocks Alarm without calling active probe
        smi_trace.unlink()
        with patch("agent_gates.cli.ExecutionManager", return_value=manager), \
             patch.object(device_probe, "run_active_probe") as mock_active:
            buf_p = StringIO()
            with patch("sys.stdout", buf_p):
                rc_p = cli_main(["probe-devices", "--workspace", "ws", "--adapter", "mock-npu", "--json"])
        self.assertEqual(rc_p, 1, buf_p.getvalue())
        out_p = json.loads(buf_p.getvalue())
        self.assertEqual(out_p["status"], "BLOCKED_ENV")
        self.assertEqual(out_p["availableDevices"], [])
        self.assertEqual(out_p["devices"][0]["passiveProbe"]["classification"], "alarm_requires_active_probe")
        mock_active.assert_not_called()

        # 3. Active probe-devices confirms usability via real L1 compute: card 2 fails L1 (BLOCKED_ENV), card 3 passes L1
        with patch("agent_gates.cli.ExecutionManager", return_value=manager):
            buf_a = StringIO()
            with patch("sys.stdout", buf_a):
                rc_a = cli_main(["probe-devices", "--workspace", "ws", "--adapter", "mock-npu", "--active", "--json"])
        self.assertEqual(rc_a, 1, buf_a.getvalue())
        out_a = json.loads(buf_a.getvalue())
        self.assertEqual(out_a["availableDevices"], ["3"])
        dev2, dev3 = out_a["devices"]
        self.assertEqual(dev2["passiveProbe"]["classification"], "alarm_pending_active_probe")
        self.assertEqual(dev2["activeDeviceProbe"]["status"], "BLOCKED_ENV")
        self.assertEqual(dev3["passiveProbe"]["classification"], "alarm_pending_active_probe")
        self.assertEqual(dev3["status"], "PASS")

        # 4. run_pool verifies card 2 L1 -> fails over to card 3 -> passes
        res = run_pool(manager, workspace="ws", adapter="mock-npu", gates=["mock-device"], verify=True)
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["selectedDeviceId"], "3")
        self.assertEqual([a["deviceId"] for a in res["attempts"]], ["2", "3"])
        self.assertEqual(res["attempts"][0]["state"], "BLOCKED_ENV")
        self.assertEqual(res["attempts"][1]["state"], "FINISHED")
        self.assertEqual(res["attempts"][1]["gateStatus"], "PASS")

    def test_standalone_windowed_adapter_runs_engine_active_probe_and_releases_lock(self):
        smi = _make_fake_smi(self.root / "fake-smi", models={"2": "Ascend950PR"}, health={"2": "OK"})
        env_paths = _install_fake_torch_env(self.root, available_devices=("2",))
        standalone_code = (
            "import fcntl, json, os, datetime\n"
            "path = os.environ['AGENT_GATES_DEVICE_LEASE_PATH']\n"
            "res = os.environ['AGENT_GATES_DEVICE_LEASE_RESOURCE']\n"
            "fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()\n"
            "win = {'resource': res, 'path': path, 'startedAt': now(), 'waited': 0.0,\n"
            "       'occupancy': 'free', 'heldSeconds': 0.01, 'releasedAt': now()}\n"
            "os.close(fd)\n"
            "print(json.dumps({'ok': True, 'deviceWindow': win}))\n"
        )
        mgr, _ = self._build_env(
            gate_code=standalone_code,
            windowed=True,
            smi_path=smi,
            ws_devices={"allowed_npu_devices": [2], "default_npu_device": 2},
            probe_cfg={
                "enabled": True,
                "cann_setup": str(env_paths["cann_setup"]),
                "conda_sh": str(env_paths["conda_sh"]),
                "conda_env": env_paths["conda_env"],
                "python": str(env_paths["python"]),
            },
        )
        res = run_pool(mgr, workspace="ws", adapter="mock-npu", gates=["mock-device"], verify=True)
        self.assertEqual(res["status"], "PASS", res)
        rec = mgr.evidence.read(res["runId"])
        self.assertEqual(rec["activeDeviceProbe"]["status"], "PASS")
        self.assertFalse(rec["activeDeviceProbe"]["lease"]["heldAcrossGate"])
        self.assertEqual(rec["gates"][0]["deviceWindow"]["resource"], "npu:2")


if __name__ == "__main__":
    unittest.main()
