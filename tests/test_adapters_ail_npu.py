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

from agent_gates import device_runtime, engine, machine_env  # noqa: E402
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
            },
        )
        self.assertFalse(manifest.resolve_recipe("ail-npu.cpu", ROOT).uses_device)
        self.assertFalse(manifest.resolve_recipe("ail-npu.build", ROOT).uses_device)
        for rid in ("ail-npu.device", "ail-npu.e2e", "ail-npu.megakernel", "ail-npu.gdn"):
            rec = manifest.resolve_recipe(rid, ROOT)
            self.assertTrue(rec.uses_device, rid)
            self.assertEqual(rec.device_window, 60.0, rid)
            self.assertIn(75, rec.blocked_exit_codes, rid)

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


if __name__ == "__main__":
    unittest.main()
