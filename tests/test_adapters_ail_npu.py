"""Offline unit and integration tests for the Host-First ail-npu adapter."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ROOT / "agent_gates" / "adapters"
AIL_PACK = ADAPTERS / "ail-npu"
GATE_SCRIPT = AIL_PACK / "scripts" / "ail_host_gate.py"
PATCH_FILE = AIL_PACK / "patches" / "simpler_cann930_ccu_namespace.patch"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_gates import device_runtime, engine, locking, machine_env  # noqa: E402
from agent_gates.evidence import EvidenceStore  # noqa: E402
from agent_gates.failover import classify_failover_eligibility  # noqa: E402
from agent_gates.locking import lock_path  # noqa: E402
from agent_gates.manifest import Manifest, ManifestError  # noqa: E402
from agent_gates.registry import Registry  # noqa: E402
from agent_gates import api_types as api  # noqa: E402


def _load_gate():
    spec = importlib.util.spec_from_file_location("ail_host_gate_test", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _init_git_repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fp = path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True, env=env)
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, env=env
    ).strip()


def _write_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


class AilNpuManifestAndParityTests(unittest.TestCase):
    def test_manifest_validates_and_detects_tamper(self):
        manifest = Manifest(AIL_PACK / "manifest.json")
        self.assertEqual(manifest.id, "ail-npu")
        self.assertIn("scripts/ail_host_gate.py", manifest.files)
        self.assertIn("patches/simpler_cann930_ccu_namespace.patch", manifest.files)
        self.assertEqual(
            set(manifest.gates),
            {
                "ail-npu-cpu",
                "ail-npu-build",
                "ail-npu-device",
                "ail-npu-e2e",
                "ail-npu-megakernel",
                "ail-npu-gdn",
                "ail-npu-model",
                "ail-npu-model-regression",
                "ail-npu-model-perf",
                "ail-npu-serving",
            },
        )
        self.assertFalse(manifest.resolve_recipe("ail-npu.cpu", ROOT).uses_device)
        self.assertFalse(manifest.resolve_recipe("ail-npu.build", ROOT).uses_device)
        for rid in (
            "ail-npu.device",
            "ail-npu.e2e",
            "ail-npu.megakernel",
            "ail-npu.gdn",
            "ail-npu.model",
            "ail-npu.model-regression",
            "ail-npu.model-perf",
            "ail-npu.serving",
        ):
            rec = manifest.resolve_recipe(rid, ROOT)
            self.assertTrue(rec.uses_device, rid)
            self.assertEqual(rec.device_window, 60.0, rid)
            self.assertIn(75, rec.blocked_exit_codes, rid)

        model_rec = manifest.resolve_recipe("ail-npu.model", ROOT)
        self.assertEqual(model_rec.timeout, 1800.0)
        self.assertEqual(model_rec.argv[model_rec.argv.index("--timeout") + 1], "1680")
        model_reg_rec = manifest.resolve_recipe("ail-npu.model-regression", ROOT)
        self.assertEqual(model_reg_rec.timeout, 3600.0)
        self.assertEqual(model_reg_rec.argv[model_reg_rec.argv.index("--timeout") + 1], "3480")
        model_perf_rec = manifest.resolve_recipe("ail-npu.model-perf", ROOT)
        self.assertEqual(model_perf_rec.timeout, 3600.0)
        self.assertEqual(model_perf_rec.argv[model_perf_rec.argv.index("--timeout") + 1], "3480")

        mk_rec = manifest.resolve_recipe("ail-npu.megakernel", ROOT)
        self.assertEqual(mk_rec.timeout, 1800.0)
        self.assertEqual(mk_rec.argv[mk_rec.argv.index("--timeout") + 1], "1500")

        gdn_rec = manifest.resolve_recipe("ail-npu.gdn", ROOT)
        self.assertEqual(gdn_rec.timeout, 1500.0)
        self.assertEqual(gdn_rec.argv[gdn_rec.argv.index("--timeout") + 1], "1200")

        for rid in manifest.recipes:
            rec = manifest.resolve_recipe(rid, ROOT)
            inner_timeout = float(rec.argv[rec.argv.index("--timeout") + 1])
            self.assertGreaterEqual(rec.timeout - inner_timeout, 60.0, rid)

        with tempfile.TemporaryDirectory() as td:
            copy_pack = Path(td) / "ail-npu"
            shutil.copytree(AIL_PACK, copy_pack, ignore=shutil.ignore_patterns("env.sh", "__pycache__"))
            self.assertEqual(Manifest(copy_pack / "manifest.json").manifest_hash, manifest.manifest_hash)
            (copy_pack / "patches" / "simpler_cann930_ccu_namespace.patch").write_text("# tampered\n")
            with self.assertRaises(ManifestError):
                Manifest(copy_pack / "manifest.json")

    def test_core_registration_and_example_env_hygiene(self):
        self.assertIn("ail-npu", machine_env.ADAPTERS)
        self.assertEqual(engine.ENV_KEYS["ail-npu"], "AIL_NPU_ENV_FILE")
        self.assertEqual(engine.OWN_PREFIX["ail-npu"], "AIL_NPU_")
        self.assertEqual(engine.DEVICE_ADAPTERS["ail-npu"], "AIL_NPU_DEVICE_ID")
        self.assertEqual(engine.EXCLUSIVE_VARIABLE["ail-npu"], "AIL_NPU_REQUIRE_EXCLUSIVE_DEVICE")

        manifest = Manifest(AIL_PACK / "manifest.json")
        with patch.dict(os.environ, {"TILEFOUNDRY_NPU_BUILD_SUBDIR": "other", "AIL_NPU_BUILD_SUBDIR": "b"}, clear=False):
            env = engine.environment(manifest)
            self.assertNotIn("TILEFOUNDRY_NPU_BUILD_SUBDIR", env)
            self.assertEqual(env["AIL_NPU_BUILD_SUBDIR"], "b")

        example = (AIL_PACK / "env.example.sh").read_text(encoding="utf-8")
        for forbidden in ("s00653124", "/home/", "/data/pri", "/data/miniconda3"):
            self.assertNotIn(forbidden, example)
        self.assertNotRegex(example, r"AIL_NPU_DEVICE_ID=[0-9]")


class AilNpuFakeStackBase(unittest.TestCase):
    """Builds an isolated fake AIL source repo, fake .ail_venv, fake .ail_deps, and fake CANN."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "AIL-src"
        self.deps = self.root / "deps"
        self.venv = self.root / "venv"
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.state_ev = self.root / "ag_evidence"
        self.state_ev.mkdir()
        self.lock_dir = self.root / "locks"
        self.dev_lock_dir = self.root / "dev_locks"
        self.lock_dir.mkdir()
        self.dev_lock_dir.mkdir()

        # 1. Fake upstream git repos + wheel + pto_isa_build.json
        self.pypto_repo = self.deps / "pypto"
        self.simpler_repo = self.pypto_repo / "runtime"
        self.pto_isa_repo = self.simpler_repo / "build" / "pto-isa"
        self.pypto_lib_repo = self.deps / "pypto-lib"

        pypto_sha = _init_git_repo(self.pypto_repo, {"pyproject.toml": "[project]\nname='pypto'\n"})
        simpler_sha = _init_git_repo(
            self.simpler_repo,
            {
                "src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp": (
                    "struct ReadyDefinition {\n"
                    "    const Binding *binding;\n"
                    "};\n\n"
                    "CcuResult ready_definition(const ReadyDefinition *definition) {\n"
                    "    namespace ccu = AscendC::ccu;\n"
                    "    const auto &binding = *definition->binding;\n"
                    "    ccu::Event ready(binding.ready_event_handle);\n"
                    "    const CcuResult rc = ccu::EventRecord(ready);\n"
                    "}\n"
                )
            },
        )
        # Apply the pinned patch in simpler checkout (matching prebuilt .ail_deps)
        subprocess.run(
            ["git", "-C", str(self.simpler_repo), "apply", str(PATCH_FILE)],
            check=True,
        )
        pto_isa_sha = _init_git_repo(self.pto_isa_repo, {"README.md": "pto-isa\n"})
        pypto_lib_sha = _init_git_repo(
            self.pypto_lib_repo,
            {"models/qwen3_8_27b/__init__.py": "# qwen3\n"},
        )

        # Build artifacts in simpler
        build_lib = self.simpler_repo / "build" / "lib"
        build_lib.mkdir(parents=True, exist_ok=True)
        built_runtimes = ["host_build_graph", "percounter", "tensormap_and_ringbuffer"]
        runtime_artifacts = {}
        for rt in built_runtimes:
            rt_dir = build_lib / "a5" / "onboard" / rt
            rt_dir.mkdir(parents=True, exist_ok=True)
            (rt_dir / "libhost_runtime.so").write_bytes(b"ELF-SO-" + rt.encode())
            runtime_artifacts[f"a5/onboard/{rt}"] = {"actual_checkout_commit": pto_isa_sha}
        pto_isa_json = build_lib / "pto_isa_build.json"
        pto_isa_json.write_text(
            json.dumps({
                "actual_checkout_commit": pto_isa_sha,
                "runtime_artifacts": runtime_artifacts,
            }),
            encoding="utf-8",
        )
        pto_isa_json_sha = _sha256(pto_isa_json)

        wheel_name = "ptoas-0.79-cp312-cp312-manylinux_2_34_x86_64.whl"
        wheel_path = self.deps / wheel_name
        wheel_path.write_bytes(b"FAKE-PTOAS-WHEEL-0.79")
        wheel_sha = _sha256(wheel_path)

        # 2. Fake CANN directory (with poisoned pypto 0.3.0 & ptoas 0.76 to test anti-shadowing!)
        self.cann_dir = self.root / "cann-9.3.0"
        cann_site = self.cann_dir / "python" / "site-packages"
        (cann_site / "pypto").mkdir(parents=True, exist_ok=True)
        (cann_site / "pypto" / "__init__.py").write_text('__version__ = "0.3.0"\n')
        _write_executable(
            self.cann_dir / "bin" / "ptoas",
            "#!/bin/sh\necho 'ptoas 0.76'\n",
        )
        self.cann_setup = self.cann_dir / "set_env.sh"
        self.cann_setup.write_text(
            f"export ASCEND_HOME_PATH={self.cann_dir}\n"
            f'export PATH="{self.cann_dir}/bin:$PATH"\n'
            f'export PYTHONPATH="{cann_site}${{PYTHONPATH:+:$PYTHONPATH}}"\n',
            encoding="utf-8",
        )

        # 3. Fake venv site-packages + real python wrapper reporting exact upstream.lock python version
        self.venv_site = self.venv / "lib" / "python3.12" / "site-packages"
        self.venv_site.mkdir(parents=True, exist_ok=True)
        for pkg, ver in (("torch", "2.10.0+cpu"), ("pypto", "0.99.0"), ("simpler", "0.99.0"), ("ptoas", "0.79")):
            pkg_dir = self.venv_site / pkg
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (pkg_dir / "__init__.py").write_text(f'__version__ = "{ver}"\n')

        _write_executable(
            self.venv / "bin" / "ptoas",
            "#!/bin/sh\necho 'ptoas 0.79'\n",
        )
        # Symlink venv/bin/python -> real_py/python3.12 (like real venvs) to verify symlink preservation!
        py_ver = ".".join(str(x) for x in sys.version_info[:3])
        real_wrapper = _write_executable(
            self.root / "real_py" / "python3.12",
            f"#!{sys.executable}\n"
            "import os, sys, sysconfig\n"
            f"VENV_SITE = {str(self.venv_site)!r}\n"
            "if len(sys.argv) >= 3 and sys.argv[1] == '-c' and 'purelib' in sys.argv[2]:\n"
            "    print(VENV_SITE)\n"
            "    raise SystemExit(0)\n"
            "if VENV_SITE not in sys.path:\n"
            "    sys.path.insert(0, VENV_SITE)\n"
            "if len(sys.argv) >= 3 and sys.argv[1] == '-m':\n"
            "    mod = sys.argv[2]\n"
            "    sys.argv = [mod, *sys.argv[3:]]\n"
            "    import runpy\n"
            "    runpy.run_module(mod, run_name='__main__')\n"
            "elif len(sys.argv) >= 2 and sys.argv[1] != '-c':\n"
            "    path = sys.argv[1]\n"
            "    sys.argv = sys.argv[1:]\n"
            "    import runpy\n"
            "    runpy.run_path(path, run_name='__main__')\n"
            "elif len(sys.argv) >= 3 and sys.argv[1] == '-c':\n"
            "    exec(sys.argv[2], {'__name__': '__main__'})\n",
        )
        (self.venv / "bin").mkdir(parents=True, exist_ok=True)
        self.fake_python = self.venv / "bin" / "python"
        self.fake_python.symlink_to(real_wrapper)

        # 4. Fake AIL source repo with upstream.lock, runners/doctor.py, fake pytest, experiments
        upstream_toml = (
            "schema_version = 1\n"
            f'[python]\nversion = "{py_ver}"\ntorch = "2.10.0+cpu"\n'
            f'[components.pypto]\ncommit = "{pypto_sha}"\n'
            f'[components.simpler]\ncommit = "{simpler_sha}"\n'
            f'built_runtimes = {json.dumps(built_runtimes)}\n'
            f'built_commit_stamp = "{simpler_sha}"\n'
            f'pto_isa_build_json_sha256 = "{pto_isa_json_sha}"\n'
            f'[components.pto_isa]\ncommit = "{pto_isa_sha}"\n'
            f'[components.ptoas]\nartifact_name = "{wheel_name}"\n'
            f'artifact_sha256 = "{wheel_sha}"\n'
            'cli_version_output = "ptoas 0.79"\n'
            f'[components.pypto_lib]\ncommit = "{pypto_lib_sha}"\n'
        )
        # Put a fake pytest module in venv_site so `-m pytest` runs offline cleanly
        (self.venv_site / "pytest.py").write_text(
            "import json, os, sys\n"
            "log = os.environ.get('AIL_TEST_TRACE_FILE')\n"
            "if log:\n"
            "    with open(log, 'a') as f:\n"
            "        f.write(json.dumps({\n"
            "            'cmd': 'pytest',\n"
            "            'argv': sys.argv[1:],\n"
            "            'ASCEND_HOME_PATH': os.environ.get('ASCEND_HOME_PATH'),\n"
            "            'AIL_CANN_SETUP': os.environ.get('AIL_CANN_SETUP'),\n"
            "            'ASCEND_RT_VISIBLE_DEVICES': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),\n"
            "            'PYTHONNOUSERSITE': os.environ.get('PYTHONNOUSERSITE'),\n"
            "            'PYPTO_PROG_BUILD_DIR': os.environ.get('PYPTO_PROG_BUILD_DIR'),\n"
            "        }) + '\\n')\n"
            "print('5 passed in 0.01s')\n",
            encoding="utf-8",
        )
        _init_git_repo(
            self.source,
            {
                "upstream.lock": upstream_toml,
                "runners/__init__.py": "",
                "runners/doctor.py": (
                    "import json, os, sys\n"
                    "trace = os.environ.get('AIL_TEST_TRACE_FILE')\n"
                    "if trace:\n"
                    "    with open(trace, 'a') as f:\n"
                    "        f.write(json.dumps({\n"
                    "            'cmd': 'doctor',\n"
                    "            'argv': sys.argv[1:],\n"
                    "            'ASCEND_HOME_PATH': os.environ.get('ASCEND_HOME_PATH'),\n"
                    "            'AIL_CANN_SETUP': os.environ.get('AIL_CANN_SETUP'),\n"
                    "            'ASCEND_RT_VISIBLE_DEVICES': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),\n"
                    "            'PYTHONNOUSERSITE': os.environ.get('PYTHONNOUSERSITE'),\n"
                    "        }) + '\\n')\n"
                    "mode = 'cpu_only' if '--cpu-only' in sys.argv else ('strict_npu' if '--strict-npu' in sys.argv else 'full')\n"
                    "if mode == 'strict_npu' and not os.environ.get('ASCEND_HOME_PATH'):\n"
                    "    print(json.dumps({'overall_status': 'FAIL', 'mode': mode}))\n"
                    "    raise SystemExit(1)\n"
                    "print(json.dumps({'overall_status': 'PASS', 'mode': mode}))\n"
                ),
            },
        )

        # 5. Fake npu-smi on PATH for check_device_ready & RunHealthMonitor
        self.smi_bin = _write_executable(
            self.root / "bin" / "npu-smi",
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('0       0        2            Ascend950PR')\n"
            "elif args[:3] == ['info', '-t', 'proc-mem']:\n"
            "    print('NPU ID : 0')\n"
            "    print('No process in device.')\n"
            "elif args[:3] == ['info', '-t', 'health']:\n"
            "    print('Health : OK')\n"
            "else:\n"
            "    print('OK')\n",
        )

        self.env_file = self.root / "ail.env"
        self.env_file.write_text(
            f"AIL_NPU_PYTHON={self.fake_python}\n"
            f"AIL_NPU_CANN_SETUP={self.cann_setup}\n"
            f"AIL_NPU_DEPS_DIR={self.deps}\n"
            f"AIL_NPU_PTOAS_ROOT={self.venv}\n"
            "AIL_NPU_BUILD_SUBDIR=build\n"
            f"AIL_NPU_EVIDENCE_DIR={self.evidence}\n",
            encoding="utf-8",
        )


class AilNpuExecutionTests(AilNpuFakeStackBase):
    def _make_engine(self) -> engine.Engine:
        return engine.Engine(
            registry=Registry(ADAPTERS),
            store=EvidenceStore(self.state_ev),
            lock_root=self.lock_dir,
            device_lock_root=self.dev_lock_dir,
        )

    def test_cpu_route_never_sources_cann_and_takes_no_npu_lease(self):
        trace_file = self.root / "trace.jsonl"
        eng = self._make_engine()
        with patch.dict(
            os.environ,
            {
                "AIL_TEST_TRACE_FILE": str(trace_file),
                "ASCEND_HOME_PATH": str(self.cann_dir),
                "LD_LIBRARY_PATH": f"{self.cann_dir}/lib64:/usr/lib",
            },
            clear=False,
        ):
            receipt = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-cpu"],
                env_file=self.env_file,
            )
        self.assertEqual(receipt["status"], "PASS", receipt)
        self.assertNotIn("authorizedDeviceId", receipt)
        self.assertNotIn("deviceLease", receipt)
        gate = receipt["gates"][0]
        obs = gate["observations"]
        self.assertTrue(obs["cannNotLoaded"])
        self.assertTrue(obs["noNpuLease"])
        self.assertTrue(obs["doctorCpuPassed"])
        self.assertEqual(obs["testsCollected"], 5)
        self.assertEqual(obs["testsPassed"], 5)
        self.assertEqual(obs["testsFailed"], 0)
        self.assertTrue(EvidenceStore(self.state_ev).verify(receipt["runId"])["valid"])

        events = [json.loads(line) for line in trace_file.read_text().splitlines()]
        self.assertEqual([e["cmd"] for e in events], ["doctor", "pytest"])
        for ev in events:
            self.assertIsNone(ev["ASCEND_HOME_PATH"])
            self.assertEqual(ev["AIL_CANN_SETUP"], "")
            self.assertEqual(ev["ASCEND_RT_VISIBLE_DEVICES"], "")
            self.assertEqual(ev["PYTHONNOUSERSITE"], "1")

    def test_build_route_verifies_upstream_lock_patch_and_anti_shadowing(self):
        eng = self._make_engine()
        receipt = eng.run(
            "ail-npu",
            self.source,
            ["ail-npu-build"],
            env_file=self.env_file,
        )
        self.assertEqual(receipt["status"], "PASS", receipt)
        obs = receipt["gates"][0]["observations"]
        self.assertTrue(obs["upstreamLockVerified"])
        self.assertTrue(obs["simplerPatchVerified"])
        self.assertTrue(obs["simplerBuildVerified"])
        self.assertTrue(obs["ptoasVerified"])
        self.assertTrue(obs["loadedRuntimeVerified"])
        self.assertTrue(obs["noCannShadowing"])
        self.assertFalse(obs["rebuiltNow"])
        self.assertEqual(obs["simplerPatch"]["status"], "already_applied")
        self.assertEqual(obs["loadedRuntime"]["modules"]["pypto"]["version"], "0.99.0")
        self.assertEqual(obs["loadedRuntime"]["ptoasCliVersion"], "ptoas 0.79")
        self.assertTrue(EvidenceStore(self.state_ev).verify(receipt["runId"])["valid"])

    def test_build_route_fails_on_tampered_wheel_or_cann_shadowing(self):
        eng = self._make_engine()
        # 1. Tamper ptoas wheel bytes -> BLOCKED_ENV (75)
        wheel = self.deps / "ptoas-0.79-cp312-cp312-manylinux_2_34_x86_64.whl"
        orig = wheel.read_bytes()
        wheel.write_bytes(b"TAMPERED")
        try:
            receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
            self.assertEqual(receipt["status"], "BLOCKED_ENV")
            self.assertIn("sha256 mismatch", receipt["gates"][0]["configReason"])
        finally:
            wheel.write_bytes(orig)

        # 2. Tamper upstream.lock commit -> BLOCKED_ENV (75)
        lock_file = self.source / "upstream.lock"
        orig_lock = lock_file.read_text(encoding="utf-8")
        lock_file.write_text(orig_lock.replace(self._head(self.pypto_repo), "0" * 40), encoding="utf-8")
        try:
            receipt_lock = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
            self.assertEqual(receipt_lock["status"], "BLOCKED_ENV")
            self.assertIn("upstream.lock commit mismatch", receipt_lock["gates"][0]["configReason"])
        finally:
            lock_file.write_text(orig_lock, encoding="utf-8")

        # 3. Simulate CANN shadowing on --device route (pypto missing from venv_site, CANN 0.3.0 leaks in)
        shutil.rmtree(self.venv_site / "pypto")
        lease_file = self.dev_lock_dir / "npu-2.lock"
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
                "AIL_NPU_ENV_FILE": str(self.env_file),
                "AIL_NPU_DEVICE_ID": "2",
                "AGENT_GATES_DEVICE_LEASE_PATH": str(lease_file),
                "AGENT_GATES_DEVICE_LEASE_RESOURCE": "npu:2",
                "AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS": "1",
            },
            clear=False,
        ):
            proc = subprocess.run(
                [sys.executable, "-B", str(GATE_SCRIPT), "--device"],
                cwd=str(self.source),
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        obs = json.loads(proc.stdout)
        self.assertFalse(obs["noCannShadowing"])
        self.assertFalse(obs["loadedRuntimeVerified"])

    def test_build_route_applies_patch_and_rebuilds_when_unpatched(self):
        # Revert the patch in simpler checkout and remove pto_isa_build.json to exercise apply + rebuild
        subprocess.run(
            ["git", "-C", str(self.simpler_repo), "checkout", "--", "src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp"],
            check=True,
        )
        build_json = self.simpler_repo / "build" / "lib" / "pto_isa_build.json"
        orig_json = build_json.read_bytes()
        build_json.unlink()

        # Fake pip module in venv_site that recreates pto_isa_build.json when building simpler
        (self.venv_site / "pip.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            f"target = Path({str(build_json)!r})\n"
            "if any('runtime' in a for a in sys.argv):\n"
            "    target.parent.mkdir(parents=True, exist_ok=True)\n"
            f"    target.write_bytes({orig_json!r})\n",
            encoding="utf-8",
        )
        eng = self._make_engine()
        receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
        self.assertEqual(receipt["status"], "PASS", receipt)
        obs = receipt["gates"][0]["observations"]
        self.assertTrue(obs["rebuiltNow"])
        self.assertEqual(obs["simplerPatch"]["status"], "applied")
        self.assertTrue(obs["simplerPatch"]["appliedNow"])
        self.assertTrue(obs["simplerBuildVerified"])

    @staticmethod
    def _head(repo: Path) -> str:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    def test_check_config_emits_structured_observation_on_missing_deps(self):
        bad_env = self.root / "bad.env"
        bad_env.write_text(
            f"AIL_NPU_PYTHON={self.fake_python}\n"
            f"AIL_NPU_CANN_SETUP={self.cann_setup}\n"
            f"AIL_NPU_DEPS_DIR={self.root / 'nonexistent_deps'}\n"
            f"AIL_NPU_PTOAS_ROOT={self.venv}\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-B", str(GATE_SCRIPT), "--check-config-build"],
            cwd=str(self.source),
            env={**os.environ, "AIL_NPU_ENV_FILE": str(bad_env)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 75)
        self.assertIn('AGENT_GATES_CONFIG:{"category": "DEPENDENCY"', proc.stderr)

    def test_simulated_device_route_and_blocked_env_failover_classification(self):
        eng = self._make_engine()
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            },
            clear=False,
        ):
            receipt = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-device"],
                env_file=self.env_file,
                device_id="2",
            )
            self.assertEqual(receipt["status"], "PASS", receipt)
            self.assertEqual(receipt["authorizedDeviceId"], "2")
            self.assertEqual(len(receipt["deviceLeaseWindows"]), 1)
            dev_gate = next(g for g in receipt["gates"] if g["gateId"] == "ail-npu-device")
            self.assertTrue(dev_gate["observations"]["doctorStrictPassed"])
            self.assertTrue(dev_gate["observations"]["windowOpened"])
            self.assertTrue(dev_gate["observations"]["windowReleased"])
            self.assertTrue(EvidenceStore(self.state_ev).verify(receipt["runId"])["valid"])

            # Now simulate quarantined Card 2 -> BLOCKED_ENV and eligible for failover
            lease_2 = lock_path("npu:2", self.dev_lock_dir)
            lease_2.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
            try:
                ident = device_runtime.process_identity(proc.pid)
                assert ident is not None
                q_path = device_runtime.quarantine_path(lease_2)
                q_path.write_text(
                    json.dumps({
                        "schema": device_runtime.QUARANTINE_SCHEMA,
                        "resource": "npu:2",
                        "device": "2",
                        "reason": "residue from crashed worker",
                        "processes": [ident],
                    }),
                    encoding="utf-8",
                )
                blocked_receipt = eng.run(
                    "ail-npu",
                    self.source,
                    ["ail-npu-device"],
                    env_file=self.env_file,
                    device_id="2",
                )
            finally:
                proc.kill()
                proc.wait(timeout=5)
                q_path.unlink(missing_ok=True)

            self.assertEqual(blocked_receipt["status"], "BLOCKED_ENV")
            blocked_dev = next(g for g in blocked_receipt["gates"] if g["gateId"] == "ail-npu-device")
            self.assertTrue(blocked_dev["deviceWindow"]["notOpened"])
            self.assertEqual(blocked_dev["observations"]["deviceOccupancy"], "quarantined")
            dec = classify_failover_eligibility(
                api.ExecutionStatus(
                    execution_id="e" * 32,
                    state=api.ExecutionState.FINISHED,
                    workspace="ws",
                    adapter="ail-npu",
                    gates=["ail-npu-device"],
                    run_id=blocked_receipt["runId"],
                    exit_reason="completed",
                    device_id="2",
                ),
                blocked_receipt,
            )
            self.assertTrue(dec.retryable)
            self.assertEqual(dec.classification, "device_quarantined")

    def test_gate_script_rejects_shell_export_conflict(self):
        gate_mod = _load_gate()
        with patch.dict(
            os.environ,
            {
                "AIL_NPU_ENV_FILE": str(self.env_file),
                "AIL_NPU_BUILD_SUBDIR": "other-build",
            },
            clear=False,
        ):
            with self.assertRaises(gate_mod.BridgeError):
                gate_mod.machine_values()

    def test_separate_ptoas_root_precedes_cann_on_path(self):
        # Remove ptoas from venv/bin and install ptoas 0.79 into a separate AIL_NPU_PTOAS_ROOT
        venv_ptoas = self.venv / "bin" / "ptoas"
        if venv_ptoas.exists():
            venv_ptoas.unlink()
        separate_ptoas = self.root / "separate_ptoas"
        _write_executable(
            separate_ptoas / "bin" / "ptoas",
            "#!/bin/sh\necho 'ptoas 0.79'\n",
        )
        sep_env = self.root / "separate_ptoas.env"
        sep_env.write_text(
            f"AIL_NPU_PYTHON={self.fake_python}\n"
            f"AIL_NPU_CANN_SETUP={self.cann_setup}\n"
            f"AIL_NPU_DEPS_DIR={self.deps}\n"
            f"AIL_NPU_PTOAS_ROOT={separate_ptoas}\n"
            "AIL_NPU_BUILD_SUBDIR=build\n"
            f"AIL_NPU_EVIDENCE_DIR={self.evidence}\n",
            encoding="utf-8",
        )
        eng = self._make_engine()
        build_receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=sep_env)
        self.assertEqual(build_receipt["status"], "PASS", build_receipt)
        build_obs = build_receipt["gates"][0]["observations"]
        self.assertTrue(build_obs["noCannShadowing"])
        self.assertTrue(build_obs["ptoasVerified"])
        self.assertEqual(
            build_obs["loadedRuntime"]["ptoasExe"],
            str((separate_ptoas / "bin" / "ptoas").resolve()),
        )
        self.assertEqual(build_obs["loadedRuntime"]["ptoasCliVersion"], "ptoas 0.79")

        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            },
            clear=False,
        ):
            dev_receipt = eng.run(
                "ail-npu", self.source, ["ail-npu-device"], env_file=sep_env, device_id="2"
            )
        self.assertEqual(dev_receipt["status"], "PASS", dev_receipt)
        dev_obs = next(g for g in dev_receipt["gates"] if g["gateId"] == "ail-npu-device")["observations"]
        self.assertTrue(dev_obs["noCannShadowing"])
        self.assertEqual(
            dev_obs["loadedRuntime"]["ptoasExe"],
            str((separate_ptoas / "bin" / "ptoas").resolve()),
        )

    def test_emit_json_minimal_fallback_retains_observation_checks_and_bounds_size(self):
        from io import StringIO

        gate_mod = _load_gate()
        payload = {
            "route": "megakernel",
            "exitCodeZero": True,
            "doctorStrictPassed": True,
            "loadedRuntimeVerified": True,
            "noCannShadowing": True,
            "upstreamLockVerified": True,
            "testsCollected": 5,
            "testsPassed": 5,
            "testsSkipped": 0,
            "testsFailed": 0,
            "testsCollectedPositive": True,
            "notAllSkipped": True,
            "probePassed": True,
            "windowOpened": True,
            "windowReleased": True,
            "occupancyRecorded": True,
            "deviceWindow": {
                "resource": "npu:2",
                "path": str(self.dev_lock_dir / "npu-2.lock"),
                "startedAt": "2026-01-01T00:00:00+00:00",
                "releasedAt": "2026-01-01T00:00:01+00:00",
                "occupancy": "free",
                "waited": 0.0,
                "quarantine": {"reason": "x" * 20000},
            },
            "healthMonitoring": {
                "outcome": "completed",
                "abort": {"kind": "device_error", "reason": "r" * 2000},
                "junk": "H" * 70000,
            },
            "loadedRuntime": {"blob": "L" * 70000},
        }
        buf = StringIO()
        with patch("sys.stdout", buf):
            gate_mod._emit_json(payload)
        raw = buf.getvalue().strip()
        self.assertLessEqual(len(raw.encode("utf-8")), gate_mod.MAX_STDOUT_BYTES)
        self.assertLessEqual(len(raw.encode("utf-8")), 65536)
        emitted = json.loads(raw)
        for key in (
            "exitCodeZero",
            "doctorStrictPassed",
            "loadedRuntimeVerified",
            "noCannShadowing",
            "testsCollected",
            "testsPassed",
            "testsSkipped",
            "testsFailed",
            "testsCollectedPositive",
            "notAllSkipped",
            "probePassed",
            "windowOpened",
            "windowReleased",
            "occupancyRecorded",
            "deviceWindow",
        ):
            self.assertIn(key, emitted, key)
        self.assertTrue(emitted["windowOpened"])
        self.assertTrue(emitted["windowReleased"])
        self.assertTrue(emitted["occupancyRecorded"])
        self.assertEqual(emitted["healthMonitoring"]["outcome"], "completed")
        self.assertEqual(emitted["healthMonitoring"]["abort"]["kind"], "device_error")

    def test_post_preflight_blocked_env_failover_alignment(self):
        eng = self._make_engine()
        status_stub = api.ExecutionStatus(
            execution_id="e" * 32,
            state=api.ExecutionState.FINISHED,
            workspace="ws",
            adapter="ail-npu",
            gates=["ail-npu-device"],
            run_id="r" * 32,
            exit_reason="completed",
            device_id="2",
        )

        # 1. Preflight passes, then post-preflight npu-smi fails (probe_unavailable)
        state_file = self.root / "smi_calls.txt"
        flaky_smi = _write_executable(
            self.root / "bin" / "flaky-smi",
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"p = pathlib.Path({str(state_file)!r})\n"
            "n = int(p.read_text()) + 1 if p.exists() else 1\n"
            "p.write_text(str(n))\n"
            "if n > 2:\n"
            "    sys.stderr.write('smi failure\\n')\n"
            "    raise SystemExit(1)\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('0       0        2            Ascend950PR')\n"
            "elif args[:3] == ['info', '-t', 'proc-mem']:\n"
            "    print('NPU ID : 0')\n"
            "    print('No process in device.')\n",
        )
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(flaky_smi),
            },
            clear=False,
        ):
            rec_probe = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-device"],
                env_file=self.env_file,
                device_id="2",
                require_exclusive_device=True,
            )
        self.assertEqual(rec_probe["status"], "BLOCKED_ENV")
        gate_probe = next(g for g in rec_probe["gates"] if g["gateId"] == "ail-npu-device")
        self.assertEqual(gate_probe["observations"]["errorCategory"], "infra")
        self.assertEqual(gate_probe["observations"]["failoverCause"], "probe_unavailable")
        self.assertEqual(gate_probe["observations"]["deviceOccupancy"], "unknown")
        dec_probe = classify_failover_eligibility(status_stub, rec_probe)
        self.assertTrue(dec_probe.retryable)
        self.assertEqual(dec_probe.classification, "probe_unavailable")

        # 2. Preflight passes, then post-preflight busy exclusive occupancy -> external_occupancy
        busy_state = self.root / "smi_busy_calls.txt"
        busy_smi = _write_executable(
            self.root / "bin" / "busy-smi",
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"p = pathlib.Path({str(busy_state)!r})\n"
            "n = int(p.read_text()) + 1 if p.exists() else 1\n"
            "p.write_text(str(n))\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('0       0        2            Ascend950PR')\n"
            "elif args[:3] == ['info', '-t', 'proc-mem']:\n"
            "    print('NPU ID : 0')\n"
            "    if n > 2:\n"
            "        print('Process id : 4321  Process name : worker  Process memory(MB) : 512')\n"
            "    else:\n"
            "        print('No process in device.')\n",
        )
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(busy_smi),
            },
            clear=False,
        ):
            rec_busy = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-device"],
                env_file=self.env_file,
                device_id="2",
                require_exclusive_device=True,
            )
        self.assertEqual(rec_busy["status"], "BLOCKED_ENV")
        gate_busy = next(g for g in rec_busy["gates"] if g["gateId"] == "ail-npu-device")
        self.assertEqual(gate_busy["observations"]["errorCategory"], "occupancy")
        self.assertEqual(gate_busy["observations"]["failoverCause"], "external_occupancy")
        self.assertEqual(gate_busy["observations"]["deviceOccupancy"], "shared(1)")
        dec_busy = classify_failover_eligibility(status_stub, rec_busy)
        self.assertTrue(dec_busy.retryable)
        self.assertEqual(dec_busy.classification, "external_occupancy")

        # 3. open_device_window BlockedEnv from device_occupancy under exclusive=1 (post-_validate_device_config)
        win_state = self.root / "smi_win_calls.txt"
        win_smi = _write_executable(
            self.root / "bin" / "win-smi",
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"p = pathlib.Path({str(win_state)!r})\n"
            "n = int(p.read_text()) + 1 if p.exists() else 1\n"
            "p.write_text(str(n))\n"
            "if n > 4:\n"
            "    sys.stderr.write('window smi failure\\n')\n"
            "    raise SystemExit(1)\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('0       0        2            Ascend950PR')\n"
            "elif args[:3] == ['info', '-t', 'proc-mem']:\n"
            "    print('NPU ID : 0')\n"
            "    print('No process in device.')\n",
        )
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(win_smi),
            },
            clear=False,
        ):
            rec_win = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-device"],
                env_file=self.env_file,
                device_id="2",
                require_exclusive_device=True,
            )
        self.assertEqual(rec_win["status"], "BLOCKED_ENV")
        gate_win = next(g for g in rec_win["gates"] if g["gateId"] == "ail-npu-device")
        self.assertEqual(gate_win["observations"]["errorCategory"], "infra")
        self.assertEqual(gate_win["observations"]["failoverCause"], "probe_unavailable")
        self.assertEqual(gate_win["observations"]["deviceOccupancy"], "unknown")
        dec_win = classify_failover_eligibility(status_stub, rec_win)
        self.assertTrue(dec_win.retryable)
        self.assertEqual(dec_win.classification, "probe_unavailable")

        # 4. Direct _classify_device_runtime_cause coverage for missing and shared occupancy
        gate_mod = _load_gate()
        exc_probe = device_runtime.DeviceRuntimeError(
            "npu-smi info -m exited 1: failed",
            category="infra",
            occupancy="unknown",
        )
        self.assertEqual(gate_mod._classify_device_runtime_cause(exc_probe), "probe_unavailable")
        exc_missing = device_runtime.DeviceRuntimeError(
            "no Ascend NPU mapped for device index 2 in `npu-smi info -m`",
            category="infra",
            occupancy="unknown",
        )
        self.assertEqual(gate_mod._classify_device_runtime_cause(exc_missing), "device_missing")
        exc_busy = device_runtime.DeviceRuntimeError(
            "device npu:2 is shared(2) and AIL_NPU_REQUIRE_EXCLUSIVE_DEVICE is set",
            category="occupancy",
            occupancy="shared(2)",
        )
        self.assertEqual(gate_mod._classify_device_runtime_cause(exc_busy), "external_occupancy")

    def test_proc_mem_207_fallback_succeeds_for_idle_card2_and_fails_closed_if_omitted(self):
        eng = self._make_engine()
        fallback_smi = _write_executable(
            self.root / "bin" / "fallback-smi",
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('0       74       0        0            Ascend950PR')\n"
            "    print('1       76       0        1            Ascend950PR')\n"
            "    print('2       84       0        2            Ascend950PR')\n"
            "elif args == ['info', '-t', 'proc-mem', '-i', '2']:\n"
            "    print('\\tNPU ID                         : 2')\n"
            "    print('Failed to query npu chip: 0 info.\\n')\n"
            "    print('Failed to query \"proc-mem\" info.')\n"
            "    raise SystemExit(207)\n"
            "elif args[:3] == ['info', '-t', 'health']:\n"
            "    print('Health Status : OK')\n"
            "elif args == ['info']:\n"
            "    if 'ASCEND_RT_VISIBLE_DEVICES' in os.environ:\n"
            "        raise SystemExit(99)\n"
            "    print('| NPU ID | Name | Health | Power(W) |')\n"
            "    print('| 0 | Ascend950PR | Alarm | 313.6 |')\n"
            "    print('| 1 | Ascend950PR | Alarm | 198.2 |')\n"
            "    print('| 2 | Ascend950PR | OK | 200.2 |')\n"
            "    print('| NPU ID | Process id | Process name | Process memory(MB) |')\n"
            "    print('| 0 | 2837347 | pytest | 278 |')\n"
            "    print('| 1 | 2498715 | python | 750 |')\n"
            "    print('| No running processes found in NPU 2 |')\n"
            "else:\n"
            "    raise SystemExit(1)\n",
        )
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(fallback_smi),
                "ASCEND_RT_VISIBLE_DEVICES": "2",
            },
            clear=False,
        ):
            rec_ok = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-device"],
                env_file=self.env_file,
                device_id="2",
                require_exclusive_device=True,
            )
        self.assertEqual(rec_ok["status"], "PASS", rec_ok)

        omitted_smi = _write_executable(
            self.root / "bin" / "omitted-smi",
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if args == ['info', '-m']:\n"
            "    print('NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name')\n"
            "    print('2       84       0        2            Ascend950PR')\n"
            "elif args == ['info', '-t', 'proc-mem', '-i', '2']:\n"
            "    print('Failed to query \"proc-mem\" info.')\n"
            "    raise SystemExit(207)\n"
            "elif args == ['info']:\n"
            "    print('| NPU ID | Name | Health | Power(W) |')\n"
            "    print('| 0 | Ascend950PR | Alarm | 313.6 |')\n"
            "    print('| NPU ID | Process id | Process name | Process memory(MB) |')\n"
            "    print('| 0 | 2837347 | pytest | 278 |')\n",
        )
        with patch.dict(
            os.environ,
            {"AGENT_GATES_SMI_COMMAND": str(omitted_smi)},
            clear=False,
        ):
            rec_omit = eng.run(
                "ail-npu",
                self.source,
                ["ail-npu-device"],
                env_file=self.env_file,
                device_id="2",
                require_exclusive_device=True,
            )
        self.assertEqual(rec_omit["status"], "BLOCKED_ENV", rec_omit)
        gate_omit = next(g for g in rec_omit["gates"] if g["gateId"] == "ail-npu-device")
        self.assertEqual(gate_omit["configObservation"]["category"], "DEVICE")
        self.assertIn("did not report NPU ID 2", gate_omit["configReason"])
        dec_omit = classify_failover_eligibility(
            api.ExecutionStatus(
                execution_id="f" * 32,
                state=api.ExecutionState.FINISHED,
                workspace="ws",
                adapter="ail-npu",
                gates=["ail-npu-device"],
                run_id=rec_omit["runId"],
                exit_reason="completed",
                device_id="2",
            ),
            rec_omit,
        )
        self.assertTrue(dec_omit.retryable)

    def test_build_route_recovers_missing_so_and_ptoas_with_no_index_without_double_patch(self):
        # 1. Remove libhost_runtime.so and ptoas from venv, ensure real recovery with --no-index
        so_path = (
            self.simpler_repo / "build" / "lib" / "a5" / "onboard"
            / "percounter" / "libhost_runtime.so"
        )
        orig_so = so_path.read_bytes()
        so_path.unlink()

        ptoas_pkg = self.venv_site / "ptoas"
        shutil.rmtree(ptoas_pkg)
        ptoas_bin = self.venv / "bin" / "ptoas"
        ptoas_bin.unlink()

        pip_trace = self.root / "pip_calls.jsonl"
        (self.venv_site / "pip.py").write_text(
            "import json, sys\nfrom pathlib import Path\n"
            f"Path({str(pip_trace)!r}).open('a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"so_target = Path({str(so_path)!r})\n"
            f"ptoas_pkg = Path({str(ptoas_pkg)!r})\n"
            f"ptoas_bin = Path({str(ptoas_bin)!r})\n"
            "if any('runtime' in a for a in sys.argv):\n"
            "    so_target.parent.mkdir(parents=True, exist_ok=True)\n"
            f"    so_target.write_bytes({orig_so!r})\n"
            "if any('ptoas-' in a and a.endswith('.whl') for a in sys.argv):\n"
            "    ptoas_pkg.mkdir(parents=True, exist_ok=True)\n"
            "    (ptoas_pkg / '__init__.py').write_text('__version__ = \"0.79\"\\n')\n"
            "    ptoas_bin.write_text('#!/bin/sh\\necho \"ptoas 0.79\"\\n')\n"
            "    ptoas_bin.chmod(0o755)\n",
            encoding="utf-8",
        )
        eng = self._make_engine()
        receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
        self.assertEqual(receipt["status"], "PASS", receipt)
        obs = receipt["gates"][0]["observations"]
        self.assertTrue(obs["rebuiltNow"])
        self.assertEqual(obs["simplerPatch"]["status"], "already_applied")
        self.assertFalse(obs["simplerPatch"]["appliedNow"])
        self.assertTrue(obs["simplerBuildVerified"])
        self.assertTrue(obs["ptoasVerified"])
        self.assertTrue(obs["loadedRuntimeVerified"])
        calls = [json.loads(line) for line in pip_trace.read_text().splitlines()]
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertIn("--no-index", call)
        self.assertTrue(any("--force-reinstall" in c and "--no-deps" in c for c in calls))

        # 2. Idempotent repeat build does not rebuild or double-patch
        receipt2 = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
        self.assertEqual(receipt2["status"], "PASS", receipt2)
        obs2 = receipt2["gates"][0]["observations"]
        self.assertFalse(obs2["rebuiltNow"])
        self.assertEqual(obs2["simplerPatch"]["status"], "already_applied")
        self.assertFalse(obs2["simplerPatch"]["appliedNow"])

    def test_build_route_recovers_fresh_venv_missing_pypto_simpler_and_ptoas(self):
        # Case D: prebuilt .ail_deps has libhost_runtime.so, while fresh venv is missing
        # pypto, simpler, and ptoas. Pre-build stack_check must still detect missing imports.
        pypto_pkg = self.venv_site / "pypto"
        simpler_pkg = self.venv_site / "simpler"
        ptoas_pkg = self.venv_site / "ptoas"
        shutil.rmtree(pypto_pkg)
        shutil.rmtree(simpler_pkg)
        shutil.rmtree(ptoas_pkg)
        ptoas_bin = self.venv / "bin" / "ptoas"
        ptoas_bin.unlink()

        pip_trace = self.root / "pip_calls_case_d.jsonl"
        (self.venv_site / "pip.py").write_text(
            "import json, sys\nfrom pathlib import Path\n"
            f"Path({str(pip_trace)!r}).open('a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"pypto_pkg = Path({str(pypto_pkg)!r})\n"
            f"simpler_pkg = Path({str(simpler_pkg)!r})\n"
            f"ptoas_pkg = Path({str(ptoas_pkg)!r})\n"
            f"ptoas_bin = Path({str(ptoas_bin)!r})\n"
            "if any(a.endswith('/pypto') for a in sys.argv):\n"
            "    pypto_pkg.mkdir(parents=True, exist_ok=True)\n"
            "    (pypto_pkg / '__init__.py').write_text('__version__ = \"0.99.0\"\\n')\n"
            "if any('runtime' in a for a in sys.argv):\n"
            "    simpler_pkg.mkdir(parents=True, exist_ok=True)\n"
            "    (simpler_pkg / '__init__.py').write_text('__version__ = \"0.99.0\"\\n')\n"
            "if any('ptoas-' in a and a.endswith('.whl') for a in sys.argv):\n"
            "    ptoas_pkg.mkdir(parents=True, exist_ok=True)\n"
            "    (ptoas_pkg / '__init__.py').write_text('__version__ = \"0.79\"\\n')\n"
            "    ptoas_bin.write_text('#!/bin/sh\\necho \"ptoas 0.79\"\\n')\n"
            "    ptoas_bin.chmod(0o755)\n",
            encoding="utf-8",
        )
        eng = self._make_engine()
        receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
        self.assertEqual(receipt["status"], "PASS", receipt)
        obs = receipt["gates"][0]["observations"]
        self.assertTrue(obs["rebuiltNow"])
        self.assertTrue(obs["simplerBuildVerified"])
        self.assertTrue(obs["ptoasVerified"])
        self.assertTrue(obs["loadedRuntimeVerified"])
        calls = [json.loads(line) for line in pip_trace.read_text().splitlines()]
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertIn("--no-index", call)
        self.assertTrue(any("--force-reinstall" in c and "--no-deps" in c for c in calls))

    def test_build_route_recovers_missing_so_and_wrong_ptoas_version(self):
        # Case E: libhost_runtime.so missing AND venv/bin/ptoas has wrong version 0.76.
        so_path = (
            self.simpler_repo / "build" / "lib" / "a5" / "onboard"
            / "percounter" / "libhost_runtime.so"
        )
        orig_so = so_path.read_bytes()
        so_path.unlink()

        ptoas_pkg = self.venv_site / "ptoas"
        ptoas_bin = self.venv / "bin" / "ptoas"
        ptoas_bin.write_text("#!/bin/sh\necho 'ptoas 0.76'\n", encoding="utf-8")
        ptoas_bin.chmod(0o755)

        pip_trace = self.root / "pip_calls_case_e.jsonl"
        (self.venv_site / "pip.py").write_text(
            "import json, sys\nfrom pathlib import Path\n"
            f"Path({str(pip_trace)!r}).open('a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"so_target = Path({str(so_path)!r})\n"
            f"ptoas_pkg = Path({str(ptoas_pkg)!r})\n"
            f"ptoas_bin = Path({str(ptoas_bin)!r})\n"
            "if any('runtime' in a for a in sys.argv):\n"
            "    so_target.parent.mkdir(parents=True, exist_ok=True)\n"
            f"    so_target.write_bytes({orig_so!r})\n"
            "if any('ptoas-' in a and a.endswith('.whl') for a in sys.argv):\n"
            "    ptoas_pkg.mkdir(parents=True, exist_ok=True)\n"
            "    (ptoas_pkg / '__init__.py').write_text('__version__ = \"0.79\"\\n')\n"
            "    ptoas_bin.write_text('#!/bin/sh\\necho \"ptoas 0.79\"\\n')\n"
            "    ptoas_bin.chmod(0o755)\n",
            encoding="utf-8",
        )
        eng = self._make_engine()
        receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
        self.assertEqual(receipt["status"], "PASS", receipt)
        obs = receipt["gates"][0]["observations"]
        self.assertTrue(obs["rebuiltNow"])
        self.assertTrue(obs["simplerBuildVerified"])
        self.assertTrue(obs["ptoasVerified"])
        self.assertTrue(obs["loadedRuntimeVerified"])
        calls = [json.loads(line) for line in pip_trace.read_text().splitlines()]
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertIn("--no-index", call)
        self.assertTrue(any("--force-reinstall" in c and "--no-deps" in c for c in calls))

    def test_build_route_rejects_dirty_pto_isa_and_pypto_lib(self):
        eng = self._make_engine()
        dirty_file = self.pto_isa_repo / "dirty_untracked.txt"
        dirty_file.write_text("dirty\n", encoding="utf-8")
        try:
            receipt = eng.run("ail-npu", self.source, ["ail-npu-build"], env_file=self.env_file)
            self.assertEqual(receipt["status"], "BLOCKED_ENV")
            self.assertIn("upstream repository must be clean", receipt["gates"][0]["configReason"])
            self.assertIn("pto_isa", receipt["gates"][0]["configReason"])
        finally:
            dirty_file.unlink(missing_ok=True)

    def test_smi_tool_not_found_maps_to_non_retryable_dependency(self):
        gate_mod = _load_gate()
        cat, err_cat, cause, _occ = gate_mod._classify_blocked_env_message("smi tool not found: npu-smi")
        self.assertEqual(cat, "DEPENDENCY")
        self.assertEqual(cause, "non_device_host_tool_missing")
        exc = device_runtime.DeviceRuntimeError("smi tool not found: npu-smi", category="infra")
        self.assertEqual(gate_mod._classify_device_runtime_cause(exc), "non_device_host_tool_missing")

    def test_explicit_numerical_failure_not_masked_by_post_run_device_runtime_error(self):
        gate_mod = _load_gate()
        # Simulate pytest failing with numerical mismatch (1 failed) while run_host_bash_monitored
        # raises DeviceRuntimeError (e.g. cleanup_incomplete / health abort) after child wrote log.
        def _fake_monitored(command_script, **_kwargs):
            # Extract pytest log path from the generated script and write a failing pytest summary
            import re as _re
            m = _re.search(r"tee\s+(\S+pytest_device\.log)", command_script)
            assert m is not None, command_script
            log_path = Path(m.group(1).strip("'\""))
            log_path.write_text(
                "FAILED tests/foundation/test_gdn.py - AssertionError: numerical mismatch max_abs=0.5\n"
                "1 failed, 2 passed in 0.12s\n",
                encoding="utf-8",
            )
            raise device_runtime.DeviceRuntimeError(
                "host command finished but processes remained",
                category="infra",
                occupancy="quarantined",
                completed=subprocess.CompletedProcess(args=["bash"], returncode=1, stdout="", stderr=""),
                completed_returncode=1,
            )

        eng = self._make_engine()
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            },
            clear=False,
        ):
            # Call _run_npu_route directly with patched run_host_bash_monitored
            values = {
                "AIL_NPU_PYTHON": str(self.fake_python),
                "AIL_NPU_CANN_SETUP": str(self.cann_setup),
                "AIL_NPU_DEPS_DIR": str(self.deps),
                "AIL_NPU_PTOAS_ROOT": str(self.venv),
                "AIL_NPU_BUILD_SUBDIR": "build",
                "AIL_NPU_EVIDENCE_DIR": str(self.evidence),
            }
            lease_file = self.dev_lock_dir / "npu-2.lock"
            with patch.dict(
                os.environ,
                {
                    "AIL_NPU_DEVICE_ID": "2",
                    "AGENT_GATES_DEVICE_LEASE_PATH": str(lease_file),
                    "AGENT_GATES_DEVICE_LEASE_RESOURCE": "npu:2",
                    "AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS": "1",
                },
                clear=False,
            ), patch.object(gate_mod.device_runtime, "run_host_bash_monitored", side_effect=_fake_monitored):
                rc, obs = gate_mod._run_npu_route("device", values, self.source, 60.0)
        self.assertEqual(rc, 1)
        self.assertTrue(obs["numericalFailurePreserved"])
        self.assertFalse(obs["numericalOk"])
        self.assertEqual(obs["testsFailed"], 1)
        self.assertEqual(obs["failoverCause"], "numerical_failure_preserved")
        self.assertIn("healthMonitoring", obs)
        # Ensure failover never retries this preserved failure
        dec = classify_failover_eligibility(
            api.ExecutionStatus(
                execution_id="e" * 32,
                state=api.ExecutionState.FINISHED,
                workspace="ws",
                adapter="ail-npu",
                gates=["ail-npu-device"],
                run_id="r" * 32,
                exit_reason="completed",
                device_id="2",
            ),
            {
                "status": "FAIL",
                "gates": [{"gateId": "ail-npu-device", "status": "FAIL", "failures": ["EXIT_CODE: 1"], "observations": obs}],
            },
        )
        self.assertFalse(dec.retryable)
        self.assertEqual(dec.classification, "fail")

    def test_shared_deps_and_venv_locks_prevent_concurrent_worktree_races(self):
        eng = self._make_engine()
        deps_res = f"deps:{os.path.realpath(str(self.deps))}"
        venv_res = f"venv:{os.path.realpath(str(self.venv))}"

        # 1. During execution, ail-npu holds both deps:<path> and venv:<path> leases in lock_root.
        observed_busy = []
        orig_pytest = (self.venv_site / "pytest.py").read_text(encoding="utf-8")
        probe_code = (
            orig_pytest
            + "\nimport fcntl, os\n"
            + f"for p in ({str(lock_path(deps_res, self.lock_dir))!r}, {str(lock_path(venv_res, self.lock_dir))!r}):\n"
            + "    fd = os.open(p, os.O_RDWR)\n"
            + "    try:\n"
            + "        try:\n"
            + "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            + "            raise AssertionError(f'expected shared lock held: {p}')\n"
            + "        except BlockingIOError:\n"
            + "            pass\n"
            + "    finally:\n"
            + "        os.close(fd)\n"
        )
        (self.venv_site / "pytest.py").write_text(probe_code, encoding="utf-8")
        try:
            receipt = eng.run("ail-npu", self.source, ["ail-npu-cpu"], env_file=self.env_file)
            self.assertEqual(receipt["status"], "PASS", receipt)
        finally:
            (self.venv_site / "pytest.py").write_text(orig_pytest, encoding="utf-8")

        # 2. A concurrent run from another linked worktree targeting the same deps/venv is blocked
        #    with LockBusy, and failover classifies deps:/venv: busy as non-retryable.
        eng.build_lock_timeout = 0.05
        source_wt2 = self.root / "AIL-wt2"
        _init_git_repo(source_wt2, {"README.md": "wt2\n"})
        for res in (deps_res, venv_res):
            with locking.ResourceLock(res, root=self.lock_dir, timeout=0.0):
                blocked_rec = eng.run("ail-npu", source_wt2, ["ail-npu-cpu"], env_file=self.env_file)
            self.assertEqual(blocked_rec["status"], "BLOCKED_ENV", blocked_rec)
            failure_msg = blocked_rec["gates"][0]["failures"][0]
            self.assertIn("resource busy:", failure_msg)
            observed_busy.append(failure_msg)
            dec_receipt = classify_failover_eligibility(
                api.ExecutionStatus(
                    execution_id="c" * 32,
                    state=api.ExecutionState.FINISHED,
                    workspace="ail",
                    adapter="ail-npu",
                    gates=["ail-npu-cpu"],
                    run_id=blocked_rec["runId"],
                    exit_reason="completed",
                    device_id=None,
                ),
                blocked_rec,
            )
            self.assertFalse(dec_receipt.retryable)
            dec_worker = classify_failover_eligibility(
                api.ExecutionStatus(
                    execution_id="d" * 32,
                    state=api.ExecutionState.FINISHED,
                    workspace="ail",
                    adapter="ail-npu",
                    gates=["ail-npu-build"],
                    run_id=None,
                    exit_reason=f"RESOURCE_BUSY: {failure_msg}",
                    device_id=None,
                ),
                None,
            )
            self.assertFalse(dec_worker.retryable)
            self.assertEqual(dec_worker.classification, "non_device_resource_busy")
        self.assertTrue(any("deps:" in msg for msg in observed_busy))
        self.assertTrue(any("venv:" in msg for msg in observed_busy))

    def test_gdn_route_discovers_existing_p1_tests_and_honors_override(self):
        eng = self._make_engine()
        trace_file = self.root / "gdn_trace.jsonl"
        (self.source / "experiments" / "gdn").mkdir(parents=True, exist_ok=True)
        (self.source / "experiments" / "__init__.py").write_text("", encoding="utf-8")
        (self.source / "experiments" / "gdn" / "__init__.py").write_text("", encoding="utf-8")
        (self.source / "experiments" / "gdn" / "run_gdn.py").write_text(
            "import json, os, sys\n"
            "trace = os.environ.get('AIL_TEST_TRACE_FILE')\n"
            "if trace:\n"
            "    with open(trace, 'a') as f:\n"
            "        f.write(json.dumps({'cmd': 'run_gdn', 'argv': sys.argv[1:]}) + '\\n')\n"
            "print('P0-GDN mode=npu passed=True npu_status=PASS')\n",
            encoding="utf-8",
        )

        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
                "AIL_TEST_TRACE_FILE": str(trace_file),
            },
            clear=False,
        ):
            # 1. AIL@main (no tests/p1/test_gdn_*.py) runs probes/test_gdn.py + run_gdn
            rec_main = eng.run("ail-npu", self.source, ["ail-npu-gdn"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_main["status"], "PASS", rec_main)
            gdn_obs = next(g for g in rec_main["gates"] if g["gateId"] == "ail-npu-gdn")["observations"]
            self.assertEqual(gdn_obs["pytestTargets"], ["tests/probes/test_gdn.py"])
            self.assertTrue(gdn_obs["probePassed"])

            # 2. Partial worktree with only test_gdn_prefill_a5.py
            p1_dir = self.source / "tests" / "p1"
            p1_dir.mkdir(parents=True, exist_ok=True)
            (p1_dir / "test_gdn_prefill_a5.py").write_text("# prefill\n", encoding="utf-8")
            rec_partial = eng.run("ail-npu", self.source, ["ail-npu-gdn"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_partial["status"], "PASS", rec_partial)
            obs_partial = next(g for g in rec_partial["gates"] if g["gateId"] == "ail-npu-gdn")["observations"]
            self.assertEqual(
                obs_partial["pytestTargets"],
                ["tests/probes/test_gdn.py", "tests/p1/test_gdn_prefill_a5.py"],
            )

            # 3. Full P1 repo with all 3 P1 A5 test files
            (p1_dir / "test_gdn_decode_a5.py").write_text("# decode\n", encoding="utf-8")
            (p1_dir / "test_gdn_block_resident.py").write_text("# block\n", encoding="utf-8")
            rec_full = eng.run("ail-npu", self.source, ["ail-npu-gdn"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_full["status"], "PASS", rec_full)
            obs_full = next(g for g in rec_full["gates"] if g["gateId"] == "ail-npu-gdn")["observations"]
            self.assertEqual(
                obs_full["pytestTargets"],
                [
                    "tests/probes/test_gdn.py",
                    "tests/p1/test_gdn_prefill_a5.py",
                    "tests/p1/test_gdn_decode_a5.py",
                    "tests/p1/test_gdn_block_resident.py",
                ],
            )

            # 4. AIL_P1_PYTEST_TARGET narrows P1 tests while preserving test_gdn.py + run_gdn
            with patch.dict(
                os.environ,
                {"AIL_P1_PYTEST_TARGET": "tests/p1/test_gdn_decode_a5.py::test_step"},
                clear=False,
            ):
                rec_override = eng.run("ail-npu", self.source, ["ail-npu-gdn"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_override["status"], "PASS", rec_override)
            obs_ov = next(g for g in rec_override["gates"] if g["gateId"] == "ail-npu-gdn")["observations"]
            self.assertEqual(
                obs_ov["pytestTargets"],
                ["tests/probes/test_gdn.py", "tests/p1/test_gdn_decode_a5.py::test_step"],
            )

            # 5. Traversal in AIL_P1_PYTEST_TARGET is rejected as BLOCKED_ENV
            with patch.dict(
                os.environ,
                {"AIL_P1_PYTEST_TARGET": "../secrets.py"},
                clear=False,
            ):
                rec_bad_target = eng.run("ail-npu", self.source, ["ail-npu-gdn"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_bad_target["status"], "BLOCKED_ENV", rec_bad_target)

            # 6. Failure inside a P1 test fails the gate with testsFailed > 0
            orig_pytest = (self.venv_site / "pytest.py").read_text(encoding="utf-8")
            (self.venv_site / "pytest.py").write_text(
                orig_pytest
                + "\nif any('test_gdn_decode_a5.py' in a for a in sys.argv):\n"
                + "    print('1 failed, 4 passed in 0.01s')\n"
                + "    raise SystemExit(1)\n",
                encoding="utf-8",
            )
            try:
                rec_fail = eng.run("ail-npu", self.source, ["ail-npu-gdn"], env_file=self.env_file, device_id="2")
            finally:
                (self.venv_site / "pytest.py").write_text(orig_pytest, encoding="utf-8")
            self.assertEqual(rec_fail["status"], "FAIL", rec_fail)
            obs_fail = next(g for g in rec_fail["gates"] if g["gateId"] == "ail-npu-gdn")["observations"]
            self.assertEqual(obs_fail["testsFailed"], 1)
            self.assertFalse(obs_fail["exitCodeZero"])

    def test_megakernel_route_runs_mk2_when_present_without_breaking_main(self):
        eng = self._make_engine()
        trace_file = self.root / "mk_trace.jsonl"
        mk_dir = self.source / "experiments" / "megakernel"
        mk_dir.mkdir(parents=True, exist_ok=True)
        (self.source / "experiments" / "__init__.py").write_text("", encoding="utf-8")
        (mk_dir / "__init__.py").write_text("", encoding="utf-8")
        (mk_dir / "run_mk1.py").write_text(
            "import json, os, sys\nfrom pathlib import Path\n"
            "trace = os.environ.get('AIL_TEST_TRACE_FILE')\n"
            "if trace:\n"
            "    with open(trace, 'a') as f:\n"
            "        f.write(json.dumps({'cmd': 'run_mk1', 'argv': sys.argv[1:]}) + '\\n')\n"
            "idx = sys.argv.index('--json-out')\n"
            "Path(sys.argv[idx + 1]).write_text(json.dumps({'runs': [{'status': 'PASS'}]}), encoding='utf-8')\n"
            "print('MK1 PASS')\n",
            encoding="utf-8",
        )

        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
                "AIL_TEST_TRACE_FILE": str(trace_file),
            },
            clear=False,
        ):
            # 1. AIL@main (no MK2 files)
            rec_main = eng.run("ail-npu", self.source, ["ail-npu-megakernel"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_main["status"], "PASS", rec_main)
            obs_main = next(g for g in rec_main["gates"] if g["gateId"] == "ail-npu-megakernel")["observations"]
            self.assertEqual(obs_main["pytestTargets"], ["tests/probes/test_mk0_mk1.py"])
            self.assertFalse(obs_main["mk2RunnerDetected"])
            self.assertTrue(obs_main["probePassed"])

            # 2. MK2 test + runner with --evidence-dir and --json-out
            (self.source / "tests" / "probes").mkdir(parents=True, exist_ok=True)
            (self.source / "tests" / "probes" / "test_mk2_gdn.py").write_text("# mk2\n", encoding="utf-8")
            (mk_dir / "run_mk2.py").write_text(
                "import argparse, json, os, sys\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--npu', action='store_true')\n"
                "p.add_argument('--warmup', type=int)\n"
                "p.add_argument('--rounds', type=int)\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out')\n"
                "args = p.parse_args()\n"
                "trace = os.environ.get('AIL_TEST_TRACE_FILE')\n"
                "if trace:\n"
                "    with open(trace, 'a') as f:\n"
                "        f.write(json.dumps({'cmd': 'run_mk2', 'argv': sys.argv[1:]}) + '\\n')\n"
                "Path(args.json_out).write_text(json.dumps({'status': 'PASS', 'passed': True}), encoding='utf-8')\n"
                "print('MK2 passed=True')\n",
                encoding="utf-8",
            )
            rec_mk2 = eng.run("ail-npu", self.source, ["ail-npu-megakernel"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_mk2["status"], "PASS", rec_mk2)
            obs_mk2 = next(g for g in rec_mk2["gates"] if g["gateId"] == "ail-npu-megakernel")["observations"]
            self.assertEqual(
                obs_mk2["pytestTargets"],
                ["tests/probes/test_mk0_mk1.py", "tests/probes/test_mk2_gdn.py"],
            )
            self.assertTrue(obs_mk2["mk2RunnerDetected"])
            self.assertTrue(obs_mk2["probePassed"])
            events = [json.loads(line) for line in trace_file.read_text().splitlines()]
            mk2_events = [e for e in events if e["cmd"] == "run_mk2"]
            self.assertEqual(len(mk2_events), 1)
            self.assertIn("--npu", mk2_events[0]["argv"])
            self.assertIn("--evidence-dir", mk2_events[0]["argv"])
            self.assertIn("--json-out", mk2_events[0]["argv"])

            # 3. Minimal run_mk2 without optional flags that fails -> gate FAIL
            (mk_dir / "run_mk2.py").write_text(
                "import argparse\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--npu', action='store_true')\n"
                "p.add_argument('--warmup', type=int)\n"
                "p.add_argument('--rounds', type=int)\n"
                "p.parse_args()\n"
                "print('MK2 passed=False')\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            rec_mk2_fail = eng.run("ail-npu", self.source, ["ail-npu-megakernel"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_mk2_fail["status"], "FAIL", rec_mk2_fail)
            obs_mk2_fail = next(g for g in rec_mk2_fail["gates"] if g["gateId"] == "ail-npu-megakernel")["observations"]
            self.assertFalse(obs_mk2_fail["probePassed"])
            self.assertFalse(obs_mk2_fail["exitCodeZero"])

    def test_cpu_route_passes_deps_weights_runs_p2_and_rejects_skips(self):
        weights_dir = self.root / ".ail_weights" / "qwen3_8_27b"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (self.source / "tests" / "p2").mkdir(parents=True, exist_ok=True)
        (self.source / "tests" / "e2e" / "p2").mkdir(parents=True, exist_ok=True)

        orig_pytest = (self.venv_site / "pytest.py").read_text(encoding="utf-8")
        (self.venv_site / "pytest.py").write_text(
            orig_pytest
            + "\nif log:\n"
            + "    with open(log, 'a') as f:\n"
            + "        f.write(json.dumps({\n"
            + "            'cmd': 'pytest_env',\n"
            + "            'AIL_DEPS_DIR': os.environ.get('AIL_DEPS_DIR'),\n"
            + "            'AIL_GDN_WEIGHTS_DIR': os.environ.get('AIL_GDN_WEIGHTS_DIR'),\n"
            + "            'AIL_WEIGHTS_DIR': os.environ.get('AIL_WEIGHTS_DIR'),\n"
            + "        }) + '\\n')\n",
            encoding="utf-8",
        )
        trace_file = self.root / "cpu_p2_trace.jsonl"
        eng = self._make_engine()
        with patch.dict(os.environ, {"AIL_TEST_TRACE_FILE": str(trace_file)}, clear=False):
            rec = eng.run("ail-npu", self.source, ["ail-npu-cpu"], env_file=self.env_file)
        self.assertEqual(rec["status"], "PASS", rec)
        events = [json.loads(line) for line in trace_file.read_text().splitlines()]
        pt_ev = next(e for e in events if e["cmd"] == "pytest")
        self.assertIn("tests/p2", pt_ev["argv"])
        self.assertIn("tests/e2e/p2", pt_ev["argv"])
        self.assertIn("not npu", pt_ev["argv"])
        env_ev = next(e for e in events if e["cmd"] == "pytest_env")
        self.assertEqual(env_ev["AIL_DEPS_DIR"], str(self.deps.resolve()))
        self.assertEqual(env_ev["AIL_GDN_WEIGHTS_DIR"], str(weights_dir.resolve()))
        self.assertEqual(env_ev["AIL_WEIGHTS_DIR"], str(weights_dir.resolve()))

        # Any skipped CPU test must fail ail-npu-cpu (testsSkipped: 0)
        (self.venv_site / "pytest.py").write_text(
            "print('4 passed, 1 skipped in 0.01s')\n",
            encoding="utf-8",
        )
        rec_skip = eng.run("ail-npu", self.source, ["ail-npu-cpu"], env_file=self.env_file)
        self.assertEqual(rec_skip["status"], "FAIL", rec_skip)
        obs_skip = next(g for g in rec_skip["gates"] if g["gateId"] == "ail-npu-cpu")["observations"]
        self.assertEqual(obs_skip["testsSkipped"], 1)

    def test_model_route_blocks_missing_weights_and_passes_smoke_regression_perf(self):
        eng = self._make_engine()
        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            },
            clear=False,
        ):
            # 1. Missing 64L weights must block cleanly with BLOCKED_ENV (exit 75)
            rec_missing = eng.run("ail-npu", self.source, ["ail-npu-model"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_missing["status"], "BLOCKED_ENV", rec_missing)
            gate_missing = next(g for g in rec_missing["gates"] if g["gateId"] == "ail-npu-model")
            self.assertEqual(gate_missing["configObservation"]["category"], "CONFIG")

            # 2. Populate full 64L weights directory, but only partial tree with test_p2_perf_r0_cpu.py
            weights_dir = self.root / ".ail_weights" / "qwen3_8_27b"
            weights_dir.mkdir(parents=True, exist_ok=True)
            for fname in (
                "p2_1_text_inventory_manifest.json",
                "embed_tokens.pt",
                "final_norm.pt",
                "lm_head.pt",
                "linear_attn_layer0.pt",
                "layer0_norms.pt",
                "layer0_mlp.pt",
            ):
                (weights_dir / fname).write_text("{}", encoding="utf-8")
            for idx in range(1, 64):
                (weights_dir / f"layer{idx}.pt").write_text("{}", encoding="utf-8")

            (self.source / "tests" / "p2").mkdir(parents=True, exist_ok=True)
            (self.source / "tests" / "p2" / "test_p2_perf_r0_cpu.py").write_text("# cpu\n", encoding="utf-8")

            for gate_id in ("ail-npu-model", "ail-npu-model-regression", "ail-npu-model-perf"):
                rec_partial = eng.run("ail-npu", self.source, [gate_id], env_file=self.env_file, device_id="2")
                self.assertEqual(rec_partial["status"], "BLOCKED_ENV", (gate_id, rec_partial))
                gate_p = next(g for g in rec_partial["gates"] if g["gateId"] == gate_id)
                self.assertFalse(gate_p["observations"]["exitCodeZero"])
                self.assertIn("Model ", gate_p["observations"]["error"])

            # 3. Populate production tests & runners (including bench_model_smoke.py and bench_paired.py)
            (self.source / "tests" / "p2" / "test_decoder_layers_real_a5.py").write_text("# dec\n", encoding="utf-8")
            (self.source / "tests" / "p2" / "test_qwen3_8_full_a5.py").write_text("# full\n", encoding="utf-8")
            (self.source / "tests" / "p2" / "test_p2_perf_gdn_composite.py").write_text("# gdn\n", encoding="utf-8")
            perf_dir = self.source / "experiments" / "p2_perf"
            perf_dir.mkdir(parents=True, exist_ok=True)
            (self.source / "experiments" / "__init__.py").write_text("", encoding="utf-8")
            (perf_dir / "__init__.py").write_text("", encoding="utf-8")
            (perf_dir / "bench_model_smoke.py").write_text(
                "import argparse, json\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "a = p.parse_args()\n"
                "Path(a.json_out).write_text(json.dumps({'passed': True, 'status': 'PASS'}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            (perf_dir / "bench_baseline.py").write_text(
                "import argparse, json\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--mode', default='perf')\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "a = p.parse_args()\n"
                "Path(a.json_out).write_text(json.dumps({'passed': True, 'status': 'PASS', 'mode': a.mode}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            (perf_dir / "bench_components.py").write_text(
                "import argparse, json\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "a = p.parse_args()\n"
                "Path(a.json_out).write_text(json.dumps({'passed': True, 'status': 'PASS'}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            (perf_dir / "bench_paired.py").write_text(
                "import argparse, json\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--mode', default='paired')\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "a = p.parse_args()\n"
                "Path(a.json_out).write_text(json.dumps({'passed': True, 'status': 'PASS', 'mode': a.mode}), encoding='utf-8')\n",
                encoding="utf-8",
            )

            rec_smoke = eng.run("ail-npu", self.source, ["ail-npu-model"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_smoke["status"], "PASS", rec_smoke)
            obs_smoke = next(g for g in rec_smoke["gates"] if g["gateId"] == "ail-npu-model")["observations"]
            self.assertEqual(obs_smoke["modelMode"], "smoke")
            self.assertEqual(obs_smoke["modelRunners"], ["experiments.p2_perf.bench_model_smoke"])
            self.assertTrue(obs_smoke["probePassed"])

            rec_reg = eng.run("ail-npu", self.source, ["ail-npu-model-regression"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_reg["status"], "PASS", rec_reg)
            obs_reg = next(g for g in rec_reg["gates"] if g["gateId"] == "ail-npu-model-regression")["observations"]
            self.assertEqual(obs_reg["modelMode"], "regression")
            self.assertIn("tests/p2/test_qwen3_8_full_a5.py", obs_reg["pytestTargets"])
            self.assertIn("tests/p2/test_p2_perf_gdn_composite.py", obs_reg["pytestTargets"])

            rec_perf = eng.run("ail-npu", self.source, ["ail-npu-model-perf"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_perf["status"], "PASS", rec_perf)
            obs_perf = next(g for g in rec_perf["gates"] if g["gateId"] == "ail-npu-model-perf")["observations"]
            self.assertEqual(obs_perf["modelMode"], "perf")
            self.assertEqual(
                obs_perf["modelRunners"],
                ["experiments.p2_perf.bench_baseline", "experiments.p2_perf.bench_components"],
            )
            self.assertTrue(obs_perf["probePassed"])

            with patch.dict(os.environ, {"AIL_MODEL_PERF_STEP": "paired"}, clear=False):
                rec_paired = eng.run("ail-npu", self.source, ["ail-npu-model-perf"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_paired["status"], "PASS", rec_paired)
            obs_paired = next(g for g in rec_paired["gates"] if g["gateId"] == "ail-npu-model-perf")["observations"]
            self.assertEqual(obs_paired["modelRunners"], ["experiments.p2_perf.bench_paired"])
            self.assertTrue(obs_paired["probePassed"])

            # Skipped pytest tests must fail ail-npu-model-perf too (testsSkipped: 0)
            orig_pytest_perf = (self.venv_site / "pytest.py").read_text(encoding="utf-8")
            (self.venv_site / "pytest.py").write_text(
                "import sys\n"
                "if any('test_p2_perf_r0_cpu.py' in a for a in sys.argv):\n"
                "    print('4 passed, 1 skipped in 0.01s')\n"
                "    sys.exit(0)\n"
                + orig_pytest_perf,
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"AIL_MODEL_PERF_STEP": "paired"}, clear=False):
                rec_perf_skip = eng.run("ail-npu", self.source, ["ail-npu-model-perf"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_perf_skip["status"], "FAIL", rec_perf_skip)
            obs_perf_skip = next(g for g in rec_perf_skip["gates"] if g["gateId"] == "ail-npu-model-perf")["observations"]
            self.assertEqual(obs_perf_skip["testsSkipped"], 1)
            (self.venv_site / "pytest.py").write_text(orig_pytest_perf, encoding="utf-8")

            # 4. Ambiguous or passed:false or missing JSON report must fail model gate
            (perf_dir / "bench_model_smoke.py").write_text(
                "import argparse, json\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "a = p.parse_args()\n"
                "Path(a.json_out).write_text(json.dumps({'passed': True}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            rec_ambig = eng.run("ail-npu", self.source, ["ail-npu-model"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_ambig["status"], "FAIL", rec_ambig)
            obs_ambig = next(g for g in rec_ambig["gates"] if g["gateId"] == "ail-npu-model")["observations"]
            self.assertFalse(obs_ambig["probePassed"])

            (perf_dir / "bench_model_smoke.py").write_text(
                "import argparse, json\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "a = p.parse_args()\n"
                "Path(a.json_out).write_text(json.dumps({'passed': False, 'status': 'FAIL'}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            rec_fail = eng.run("ail-npu", self.source, ["ail-npu-model"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_fail["status"], "FAIL", rec_fail)
            obs_fail = next(g for g in rec_fail["gates"] if g["gateId"] == "ail-npu-model")["observations"]
            self.assertFalse(obs_fail["probePassed"])

            (perf_dir / "bench_model_smoke.py").write_text(
                "import argparse\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--evidence-dir')\n"
                "p.add_argument('--json-out', required=True)\n"
                "p.parse_args()\n",
                encoding="utf-8",
            )
            rec_nojson = eng.run("ail-npu", self.source, ["ail-npu-model"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_nojson["status"], "FAIL", rec_nojson)
            obs_nojson = next(g for g in rec_nojson["gates"] if g["gateId"] == "ail-npu-model")["observations"]
            self.assertFalse(obs_nojson["probePassed"])

            # 5. Direct _run_npu_route check: empty model_runner_modules in perf mode fails
            gate_mod = _load_gate()
            with patch.object(
                gate_mod,
                "_resolve_model_targets",
                return_value=(["tests/p2/test_p2_perf_r0_cpu.py"], []),
            ):
                lease_file = self.dev_lock_dir / "npu-2.lock"
                values = {
                    "AIL_NPU_PYTHON": str(self.fake_python),
                    "AIL_NPU_CANN_SETUP": str(self.cann_setup),
                    "AIL_NPU_DEPS_DIR": str(self.deps),
                    "AIL_NPU_PTOAS_ROOT": str(self.venv),
                    "AIL_NPU_BUILD_SUBDIR": "build",
                    "AIL_NPU_EVIDENCE_DIR": str(self.evidence),
                }
                with patch.dict(
                    os.environ,
                    {
                        "AIL_NPU_DEVICE_ID": "2",
                        "AGENT_GATES_DEVICE_LEASE_PATH": str(lease_file),
                        "AGENT_GATES_DEVICE_LEASE_RESOURCE": "npu:2",
                        "AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS": "1",
                    },
                    clear=False,
                ):
                    rc_empty, obs_empty = gate_mod._run_npu_route(
                        "model", values, self.source, 60.0, model_mode="perf"
                    )
            self.assertEqual(rc_empty, 1)
            self.assertFalse(obs_empty["probePassed"])

            # 6. Smoke fallback when bench_model_smoke.py absent -> uses test_qwen3_8_full_a5.py with -k filter
            (perf_dir / "bench_model_smoke.py").unlink()
            trace_file = self.root / "model_fallback_trace.jsonl"
            with patch.dict(os.environ, {"AIL_TEST_TRACE_FILE": str(trace_file)}, clear=False):
                rec_smoke_fb = eng.run("ail-npu", self.source, ["ail-npu-model"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_smoke_fb["status"], "PASS", rec_smoke_fb)
            obs_fb = next(g for g in rec_smoke_fb["gates"] if g["gateId"] == "ail-npu-model")["observations"]
            self.assertEqual(obs_fb["pytestTargets"], ["tests/p2/test_qwen3_8_full_a5.py"])
            self.assertEqual(obs_fb["modelRunners"], [])
            pt_events = [json.loads(line) for line in trace_file.read_text().splitlines() if '"pytest"' in line]
            self.assertTrue(
                any(
                    "test_npu_qwen3_8_64l_prefill_t17_and_t130_plus_32_decode_logits_parity" in e["argv"]
                    for e in pt_events
                )
            )

            # 7. Missing bench_paired.py under AIL_MODEL_PERF_STEP=paired blocks with BLOCKED_ENV
            (perf_dir / "bench_paired.py").unlink()
            with patch.dict(os.environ, {"AIL_MODEL_PERF_STEP": "paired"}, clear=False):
                rec_missing_paired = eng.run(
                    "ail-npu", self.source, ["ail-npu-model-perf"], env_file=self.env_file, device_id="2"
                )
            self.assertEqual(rec_missing_paired["status"], "BLOCKED_ENV", rec_missing_paired)

            # 8. Missing test_qwen3_8_full_a5.py blocks regression with BLOCKED_ENV
            (self.source / "tests" / "p2" / "test_qwen3_8_full_a5.py").unlink()
            rec_missing_reg = eng.run(
                "ail-npu", self.source, ["ail-npu-model-regression"], env_file=self.env_file, device_id="2"
            )
            self.assertEqual(rec_missing_reg["status"], "BLOCKED_ENV", rec_missing_reg)

    def test_serving_gate_and_cpu_serving_discovery(self):
        serving_dir = self.source / "tests" / "serving"
        serving_dir.mkdir(parents=True, exist_ok=True)
        (serving_dir / "test_p3_serving_cpu.py").write_text("# serving cpu\n", encoding="utf-8")
        p5_dir = self.source / "tests" / "p5"
        p5_dir.mkdir(parents=True, exist_ok=True)
        (p5_dir / "test_p5_cpu.py").write_text("# p5 cpu\n", encoding="utf-8")
        p6_dir = self.source / "tests" / "p6"
        p6_dir.mkdir(parents=True, exist_ok=True)
        (p6_dir / "test_p6_cpu.py").write_text("# p6 cpu\n", encoding="utf-8")
        p7_dir = self.source / "tests" / "p7"
        p7_dir.mkdir(parents=True, exist_ok=True)
        (p7_dir / "test_p7_cpu.py").write_text("# p7 cpu\n", encoding="utf-8")
        p8_dir = self.source / "tests" / "p8"
        p8_dir.mkdir(parents=True, exist_ok=True)
        (p8_dir / "test_p8_cpu.py").write_text("# p8 cpu\n", encoding="utf-8")

        trace_file = self.root / "cpu_serving_trace.jsonl"
        eng = self._make_engine()
        with patch.dict(os.environ, {"AIL_TEST_TRACE_FILE": str(trace_file)}, clear=False):
            rec_cpu = eng.run("ail-npu", self.source, ["ail-npu-cpu"], env_file=self.env_file)
        self.assertEqual(rec_cpu["status"], "PASS", rec_cpu)
        pt_ev = next(
            json.loads(line) for line in trace_file.read_text().splitlines() if '"pytest"' in line
        )
        self.assertIn("tests/serving", pt_ev["argv"])
        self.assertIn("tests/p5", pt_ev["argv"])
        self.assertIn("tests/p6", pt_ev["argv"])
        self.assertIn("tests/p7", pt_ev["argv"])
        self.assertIn("tests/p8", pt_ev["argv"])

        with patch.dict(
            os.environ,
            {
                "AGENT_GATES_SMI_COMMAND": str(self.smi_bin),
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            },
            clear=False,
        ):
            # 1. Missing 64L weights must block ail-npu-serving with BLOCKED_ENV
            rec_missing_w = eng.run("ail-npu", self.source, ["ail-npu-serving"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_missing_w["status"], "BLOCKED_ENV", rec_missing_w)

            # 2. Populate full 64L weights, but missing test_p3_serving_real_a5.py -> BLOCKED_ENV
            weights_dir = self.root / ".ail_weights" / "qwen3_8_27b"
            weights_dir.mkdir(parents=True, exist_ok=True)
            for fname in (
                "p2_1_text_inventory_manifest.json",
                "embed_tokens.pt",
                "final_norm.pt",
                "lm_head.pt",
                "linear_attn_layer0.pt",
                "layer0_norms.pt",
                "layer0_mlp.pt",
            ):
                (weights_dir / fname).write_text("{}", encoding="utf-8")
            for idx in range(1, 64):
                (weights_dir / f"layer{idx}.pt").write_text("{}", encoding="utf-8")

            rec_missing_t = eng.run("ail-npu", self.source, ["ail-npu-serving"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_missing_t["status"], "BLOCKED_ENV", rec_missing_t)

            # 3. Populate test_p3_serving_real_a5.py -> PASS
            (serving_dir / "test_p3_serving_real_a5.py").write_text("# serving npu\n", encoding="utf-8")
            rec_pass = eng.run("ail-npu", self.source, ["ail-npu-serving"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_pass["status"], "PASS", rec_pass)
            obs_srv = next(g for g in rec_pass["gates"] if g["gateId"] == "ail-npu-serving")["observations"]
            self.assertEqual(obs_srv["pytestTargets"], ["tests/serving/test_p3_serving_real_a5.py"])
            self.assertEqual(obs_srv["weightsDir"], str(weights_dir.resolve()))
            self.assertEqual(obs_srv["testsSkipped"], 0)

            # 4. Skipped test must fail ail-npu-serving (testsSkipped: 0)
            orig_pytest = (self.venv_site / "pytest.py").read_text(encoding="utf-8")
            (self.venv_site / "pytest.py").write_text(
                "import sys\n"
                "if any('test_p3_serving_real_a5.py' in a for a in sys.argv):\n"
                "    print('0 passed, 1 skipped in 0.01s')\n"
                "    sys.exit(0)\n"
                + orig_pytest,
                encoding="utf-8",
            )
            rec_skip = eng.run("ail-npu", self.source, ["ail-npu-serving"], env_file=self.env_file, device_id="2")
            self.assertEqual(rec_skip["status"], "FAIL", rec_skip)
            obs_skip = next(g for g in rec_skip["gates"] if g["gateId"] == "ail-npu-serving")["observations"]
            self.assertEqual(obs_skip["testsSkipped"], 1)


if __name__ == "__main__":
    unittest.main()
