"""Offline unit tests for the host-local triton-ascend Adapter."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_gates import engine, machine_env
from agent_gates.manifest import Manifest
from agent_gates.registry import Registry

ADAPTER = ROOT / "agent_gates" / "adapters" / "triton-ascend"
SCRIPT = ADAPTER / "scripts" / "triton_ascend_gate.py"


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GATE = load_script(SCRIPT, "triton_ascend_gate_test")


class ManifestAndWiringCase(unittest.TestCase):
    def test_manifest_pins_digest_and_recipes(self):
        raw = json.loads((ADAPTER / "manifest.json").read_text(encoding="utf-8"))
        manifest = Manifest(ADAPTER / "manifest.json")
        self.assertEqual(manifest.id, "triton-ascend")
        self.assertEqual(Registry().get("triton-ascend").id, "triton-ascend")
        self.assertIs(raw["permissions"]["hostExecution"], True)
        self.assertIs(raw["permissions"]["sourceWrite"], False)
        for rel, digest in raw["files"].items():
            self.assertEqual(hashlib.sha256((ADAPTER / rel).read_bytes()).hexdigest(), digest)

        build_recipe = manifest.resolve_recipe("triton-ascend.build", manifest.root)
        cpu_recipe = manifest.resolve_recipe("triton-ascend.cpu", manifest.root)
        dev_recipe = manifest.resolve_recipe("triton-ascend.device", manifest.root)
        self.assertFalse(build_recipe.uses_device)
        self.assertIsNone(build_recipe.device_window)
        self.assertFalse(cpu_recipe.uses_device)
        self.assertIsNone(cpu_recipe.device_window)
        self.assertTrue(dev_recipe.uses_device)
        self.assertEqual(dev_recipe.device_window, 60.0)
        self.assertIn(75, build_recipe.blocked_exit_codes)
        self.assertIn(75, cpu_recipe.blocked_exit_codes)
        self.assertIn(75, dev_recipe.blocked_exit_codes)
        self.assertEqual(
            manifest.order(["triton-ascend-device"]),
            ["triton-ascend-cpu", "triton-ascend-device"],
        )

    def test_engine_and_machine_env_parity(self):
        self.assertEqual(
            tuple(sorted(GATE.TOOLCHAIN_KEYS)),
            tuple(sorted(machine_env.TRITON_ASCEND_KEYS)),
        )
        self.assertEqual(machine_env.ADAPTERS["triton-ascend"]["prefix"], "TRITON_ASCEND_")
        self.assertEqual(machine_env.ADAPTERS["triton-ascend"]["selector"], "TRITON_ASCEND_ENV_FILE")
        self.assertEqual(engine.ENV_KEYS["triton-ascend"], "TRITON_ASCEND_ENV_FILE")
        self.assertEqual(engine.OWN_PREFIX["triton-ascend"], "TRITON_ASCEND_")
        self.assertEqual(engine.DEVICE_ADAPTERS["triton-ascend"], "TRITON_ASCEND_DEVICE_ID")
        self.assertEqual(
            engine.EXCLUSIVE_VARIABLE["triton-ascend"],
            "TRITON_ASCEND_REQUIRE_EXCLUSIVE_DEVICE",
        )
        self.assertEqual(machine_env.DEVICE_ADAPTER_IDS, frozenset(engine.DEVICE_ADAPTERS))
        self.assertTrue(machine_env.is_device_adapter("triton-ascend"))


class ConfigAndValidationCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src = self.root / "triton-ascend"
        for sub in (
            "third_party/ascend/unittest/tla_ut",
            "third_party/ascend/AscendNPU-IR",
        ):
            (self.src / sub).mkdir(parents=True)
        (self.src / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8")
        (self.src / "setup.py").write_text("# setup\n", encoding="utf-8")
        (self.src / "third_party/ascend/CMakeLists.txt").write_text("# ascend\n", encoding="utf-8")
        (self.src / "third_party/ascend/unittest/tla_ut/test_jit.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )
        (self.src / "third_party/ascend/unittest/tla_ut/test_range.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )
        self.ext_ir = self.root / "ext-AscendNPU-IR"
        self.ext_ir.mkdir()
        (self.ext_ir / "CMakeLists.txt").write_text("# ir\n", encoding="utf-8")

        self.cann = self.root / "set_env.sh"
        self.cann.write_text("#!/bin/sh\n", encoding="utf-8")
        self.conda_sh = self.root / "conda.sh"
        self.conda_sh.write_text("conda() { :; }\n", encoding="utf-8")
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        for tool in ("python3", "clang", "clang++", "ld.lld", "ninja"):
            p = self.bin_dir / tool
            p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            p.chmod(0o755)
        self.llvm = self.root / "llvm-install"
        for sub in ("include", "lib", "bin"):
            (self.llvm / sub).mkdir(parents=True)
        (self.llvm / "bin/FileCheck").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.work_root = self.root / "work-root"
        self.env_file = self.root / "machine.env"
        self.write_env()

    def write_env(self, **overrides):
        data = {
            "TRITON_ASCEND_CANN_SETUP": str(self.cann),
            "TRITON_ASCEND_CONDA_SH": str(self.conda_sh),
            "TRITON_ASCEND_CONDA_ENV": "megakernel-npu",
            "TRITON_ASCEND_PYTHON": str(self.bin_dir / "python3"),
            "TRITON_ASCEND_LLVM_SYSPATH": str(self.llvm),
            "TRITON_ASCEND_ASCENDNPU_IR_SRC": str(self.ext_ir),
            "TRITON_ASCEND_WORK_ROOT": str(self.work_root),
            "TRITON_ASCEND_BUILD_SUBDIR": "build",
            "TRITON_ASCEND_NINJA_JOBS": "16",
            "TRITON_ASCEND_LINK_JOBS": "2",
            "TRITON_ASCEND_BUILD_UT": "OFF",
        }
        data.update(overrides)
        self.env_file.write_text("".join(f"{k}={v}\n" for k, v in data.items()), encoding="utf-8")

    def test_preflights_pass_and_enforce_constraints(self):
        old_cwd = os.getcwd()
        try:
            os.chdir(self.src)
            base_env = {"TRITON_ASCEND_ENV_FILE": str(self.env_file), "PATH": str(self.bin_dir)}
            with patch.dict(os.environ, base_env, clear=True):
                self.assertEqual(GATE.main(["--check-config-build"]), 0)
                self.assertEqual(GATE.main(["--check-config-cpu"]), 0)
                self.assertEqual(GATE.main(["--check-config-device"]), 0)

            # Reject > 16 cores.
            self.write_env(TRITON_ASCEND_NINJA_JOBS="17")
            with patch.dict(os.environ, base_env, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    GATE.main(["--check-config-build"])
                self.assertEqual(caught.exception.code, 75)

            # Reject WORK_ROOT inside --source.
            self.write_env(TRITON_ASCEND_WORK_ROOT=str(self.src / "inside"))
            with patch.dict(os.environ, base_env, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    GATE.main(["--check-config-build"])
                self.assertEqual(caught.exception.code, 75)

            # Reject missing external AscendNPU-IR and empty submodule fallback.
            self.write_env(TRITON_ASCEND_ASCENDNPU_IR_SRC="")
            with patch.dict(os.environ, base_env, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    GATE.main(["--check-config-build"])
                self.assertEqual(caught.exception.code, 75)

            # Accept initialized submodule when TRITON_ASCEND_ASCENDNPU_IR_SRC is empty.
            (self.src / "third_party/ascend/AscendNPU-IR/CMakeLists.txt").write_text("# sub\n", encoding="utf-8")
            with patch.dict(os.environ, base_env, clear=True):
                self.assertEqual(GATE.main(["--check-config-build"]), 0)

            # Reject path traversal in test paths.
            self.write_env(TRITON_ASCEND_CPU_TESTS="../escape.py")
            with patch.dict(os.environ, base_env, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    GATE.main(["--check-config-cpu"])
                self.assertEqual(caught.exception.code, 75)

            # Reject launch keys inside env.sh.
            self.env_file.write_text("TRITON_ASCEND_DEVICE_ID=0\n", encoding="utf-8")
            with patch.dict(os.environ, base_env, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    GATE.main(["--check-config-cpu"])
                self.assertEqual(caught.exception.code, 75)

            # Reject contradicting shell export.
            self.write_env()
            with patch.dict(os.environ, {**base_env, "TRITON_ASCEND_CONDA_ENV": "other"}, clear=True):
                with self.assertRaises(SystemExit) as caught:
                    GATE.main(["--check-config-cpu"])
                self.assertEqual(caught.exception.code, 75)
        finally:
            os.chdir(old_cwd)


class StagingAndWindowCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_prepare_stage_creates_git_repo_and_syncs_updates_without_touching_source(self):
        src = self.root / "src"
        work_root = self.root / "work"
        (src / "python/triton").mkdir(parents=True)
        (src / "python/triton/a.py").write_text("x = 1\n", encoding="utf-8")
        (src / "third_party/ascend/AscendNPU-IR").mkdir(parents=True)
        (src / "third_party/ascend/AscendNPU-IR/ignored.txt").write_text("skip\n", encoding="utf-8")

        stage = GATE._prepare_stage(src, work_root)
        self.assertTrue((stage / ".git").is_dir())
        self.assertEqual((stage / "python/triton/a.py").read_text(encoding="utf-8"), "x = 1\n")
        self.assertFalse((stage / "third_party/ascend/AscendNPU-IR/ignored.txt").exists())

        # Simulate setup_patch.py mutating stage, then verify next _prepare_stage resets and syncs.
        (stage / "python/triton/a.py").write_text("patched\n", encoding="utf-8")
        (src / "python/triton/a.py").write_text("x = 2\n", encoding="utf-8")
        ext_ir = self.root / "ext-ir"
        ext_ir.mkdir()
        (ext_ir / "CMakeLists.txt").write_text("#\n", encoding="utf-8")
        stage2 = GATE._prepare_stage(src, work_root, npu_ir_src=ext_ir)
        self.assertEqual(stage2, stage)
        self.assertEqual((stage / "python/triton/a.py").read_text(encoding="utf-8"), "x = 2\n")
        self.assertTrue((stage / "third_party/ascend/AscendNPU-IR").is_symlink())
        self.assertEqual((stage / "third_party/ascend/AscendNPU-IR").resolve(), ext_ir.resolve())
        self.assertFalse((src / "third_party/ascend/AscendNPU-IR").is_symlink())

    def test_cpu_fails_closed_with_blocked_env_when_isolated_build_missing(self):
        src = self.root / "src"
        (src / "third_party/ascend/unittest/tla_ut").mkdir(parents=True)
        (src / "third_party/ascend/CMakeLists.txt").write_text("#\n", encoding="utf-8")
        (src / "third_party/ascend/unittest/tla_ut/test_jit.py").write_text("def test_a(): pass\n", encoding="utf-8")
        (src / "third_party/ascend/unittest/tla_ut/test_range.py").write_text("def test_b(): pass\n", encoding="utf-8")
        work_root = self.root / "work"
        work_root.mkdir()
        values = {
            "TRITON_ASCEND_CANN_SETUP": str(self.root / "cann.sh"),
            "TRITON_ASCEND_CONDA_SH": str(self.root / "conda.sh"),
            "TRITON_ASCEND_CONDA_ENV": "megakernel-npu",
            "TRITON_ASCEND_PYTHON": str(self.root / "py"),
            "TRITON_ASCEND_WORK_ROOT": str(work_root),
        }
        (self.root / "cann.sh").write_text("", encoding="utf-8")
        (self.root / "conda.sh").write_text("", encoding="utf-8")
        py = self.root / "py"
        py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        py.chmod(0o755)
        with self.assertRaises(GATE.BridgeError):
            GATE.cpu_tests(values, src, 30.0)


if __name__ == "__main__":
    unittest.main()
