#!/usr/bin/env python3
"""Host-local engineering gate for Ascend Inference Lab (ail-npu Adapter)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from typing import Any, Iterator, NoReturn

_REPO_ROOT = Path(__file__).resolve().parents[4]
if (_REPO_ROOT / "agent_gates").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent_gates import adapter_runtime, device_runtime  # noqa: E402

PROG = "ail-npu-gate"
ADAPTER_DIR = Path(__file__).resolve().parent.parent
PATCH_REL_PATH = Path("patches") / "simpler_cann930_ccu_namespace.patch"
SIMPLER_PATCH_TARGET_REL = Path("src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp")
MAX_STDOUT_BYTES = 60000

# Kept in exact parity with agent_gates.machine_env.AIL_NPU_KEYS.
AIL_NPU_KEYS = (
    "AIL_NPU_PYTHON",
    "AIL_NPU_CANN_SETUP",
    "AIL_NPU_DEPS_DIR",
    "AIL_NPU_PTOAS_ROOT",
    "AIL_NPU_BUILD_SUBDIR",
    "AIL_NPU_EVIDENCE_DIR",
)
TOOLCHAIN_KEYS = AIL_NPU_KEYS
ALLOWED_KEYS = set(TOOLCHAIN_KEYS)

NOT_MACHINE_KEYS = frozenset({
    "AIL_NPU_ENV_FILE",
    "AIL_NPU_DEVICE_ID",
    "AIL_NPU_REQUIRE_EXCLUSIVE_DEVICE",
})

_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SAFE_BUILD_SUBDIR = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_PYTEST_NODE_RE = re.compile(r"^[A-Za-z0-9_.\[\],:/-]+$")

P1_GDN_TEST_FILES = (
    "tests/p1/test_gdn_prefill_a5.py",
    "tests/p1/test_gdn_decode_a5.py",
    "tests/p1/test_gdn_block_resident.py",
)
MODEL_REGRESSION_TEST_FILES = (
    "tests/p2/test_decoder_layers_real_a5.py",
    "tests/p2/test_qwen3_8_full_a5.py",
    "tests/p2/test_p2_perf_r0_cpu.py",
)
MODEL_MODES = ("smoke", "regression", "perf")
SERVING_REQUIRED_TEST_FILE = "tests/serving/test_p3_serving_real_a5.py"
MK2_TEST_FILE = "tests/probes/test_mk2_gdn.py"
MK2_RUNNER_REL = "experiments/megakernel/run_mk2.py"

_CANN_ENV_VARS_TO_STRIP = (
    "ASCEND_HOME_PATH",
    "ASCEND_OPP_PATH",
    "ASCEND_AICPU_PATH",
    "ASCEND_TOOLKIT_HOME",
    "TOOLCHAIN_HOME",
    "ASCEND_CUSTOM_PATH",
    "ASCEND_TENSOR_COMPILER_INCLUDE",
    "ATB_HOME_PATH",
)

_LOADED_STACK_CHECK_SCRIPT = r"""
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

spec = json.loads(os.environ["AIL_GATE_STACK_SPEC"])
ascend_home = os.environ.get("ASCEND_HOME_PATH", "")

def is_cann_shadowed(mod_file: str | None) -> bool:
    if not mod_file:
        return False
    resolved = Path(mod_file).resolve()
    if ascend_home:
        cann_site = (Path(ascend_home) / "python" / "site-packages").resolve()
        if resolved == cann_site or cann_site in resolved.parents:
            return True
    norm = str(resolved).replace("\\", "/")
    return "cann-" in norm and "/python/site-packages/" in norm

def pkg_ver(name: str, mod: object) -> str | None:
    v = getattr(mod, "__version__", None)
    if isinstance(v, str) and v:
        return v
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

errors: list[str] = []
py_ver = ".".join(str(x) for x in sys.version_info[:3])
exp_py = spec.get("pythonVersion")
if exp_py and py_ver != exp_py:
    errors.append(f"python version mismatch: expected {exp_py}, got {py_ver}")

if os.environ.get("PYTHONNOUSERSITE") != "1":
    errors.append(f"PYTHONNOUSERSITE={os.environ.get('PYTHONNOUSERSITE')!r} (expected '1')")

modules: dict[str, dict[str, object]] = {}
no_shadowing = True
for name in ("torch", "pypto", "simpler", "ptoas"):
    try:
        mod = importlib.import_module(name)
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None:
            mpath = getattr(mod, "__path__", None)
            if mpath:
                mod_file = next(iter(mpath), None)
        shadowed = is_cann_shadowed(mod_file)
        if shadowed:
            no_shadowing = False
            errors.append(f"{name} shadowed by CANN: {mod_file}")
        ver = pkg_ver(name, mod)
        modules[name] = {
            "version": ver,
            "file": str(Path(mod_file).resolve()) if mod_file else None,
            "cannShadowed": shadowed,
        }
    except Exception as exc:
        errors.append(f"failed to import {name}: {type(exc).__name__}: {exc}")

exp_torch = spec.get("torchVersion")
if exp_torch and modules.get("torch", {}).get("version") != exp_torch:
    errors.append(
        f"torch version mismatch: expected {exp_torch}, got {modules.get('torch', {}).get('version')}"
    )

deps_dir = spec.get("depsDir")
pypto_lib_root = Path(deps_dir) / "pypto-lib" if deps_dir else None
pypto_lib_ok = False
if pypto_lib_root is not None and pypto_lib_root.is_dir():
    resolved_lib = pypto_lib_root.resolve()
    on_sys_path = False
    for p in sys.path:
        if not p:
            continue
        try:
            if Path(p).resolve() == resolved_lib:
                on_sys_path = True
                break
        except OSError:
            continue
    if not on_sys_path:
        errors.append(f"pypto-lib not on sys.path: {resolved_lib}")
    else:
        pypto_lib_ok = (resolved_lib / "models" / "qwen3_8_27b").is_dir()
        if not pypto_lib_ok:
            errors.append(f"pypto-lib missing models/qwen3_8_27b under {resolved_lib}")

ptoas_exe = shutil.which("ptoas")
ptoas_cli_ver = None
if not ptoas_exe:
    errors.append("ptoas executable not found on PATH")
else:
    if ascend_home:
        try:
            if Path(ptoas_exe).resolve().is_relative_to(Path(ascend_home).resolve()):
                no_shadowing = False
                errors.append(f"ptoas shadowed by CANN: {ptoas_exe}")
        except OSError:
            pass
    proc = subprocess.run([ptoas_exe, "--version"], capture_output=True, text=True, check=False)
    ptoas_cli_ver = ((proc.stdout or "") + (proc.stderr or "")).strip()
    exp_ptoas_cli = spec.get("ptoasCliVersion")
    if proc.returncode != 0:
        errors.append(f"ptoas --version failed (exit {proc.returncode}): {ptoas_cli_ver}")
    elif exp_ptoas_cli and ptoas_cli_ver != exp_ptoas_cli:
        errors.append(f"ptoas --version mismatch: expected {exp_ptoas_cli!r}, got {ptoas_cli_ver!r}")

out = {
    "pythonVersion": py_ver,
    "pythonExecutable": sys.executable,
    "ascendHomePath": ascend_home or None,
    "modules": modules,
    "pyptoLibPath": str(pypto_lib_root.resolve()) if pypto_lib_root else None,
    "pyptoLibOk": pypto_lib_ok,
    "ptoasExe": ptoas_exe,
    "ptoasCliVersion": ptoas_cli_ver,
    "noCannShadowing": no_shadowing,
    "loadedRuntimeVerified": not errors,
    "errors": errors,
}
print(json.dumps(out))
raise SystemExit(0 if not errors else 1)
"""


class BridgeError(ValueError):
    """A machine configuration or environment defect mapped to BLOCKED_ENV (75)."""

    EXIT = adapter_runtime.BLOCKED_ENV

    def __init__(
        self,
        message: str,
        *,
        config_category: str = "CONFIG",
        error_category: str = "environment",
        failover_cause: str | None = None,
        device_occupancy: str | None = None,
    ) -> None:
        super().__init__(message)
        self.config_category = config_category
        self.error_category = error_category
        self.failover_cause = failover_cause
        self.device_occupancy = device_occupancy


def _classify_blocked_env_message(message: str) -> tuple[str, str, str, str | None]:
    """Map adapter_runtime.BlockedEnv text to (config_cat, err_cat, failover_cause, occupancy)."""
    low = message.lower()
    if "is busy" in low:
        pids = len(re.findall(r"\bpid=", message))
        occ = f"shared({pids})" if pids > 0 else "unknown"
        return "RESOURCE", "occupancy", "external_occupancy", occ
    if "no ascend npu mapped" in low:
        return "DEVICE", "infra", "device_missing", "unknown"
    if "smi tool not found" in low:
        return "DEPENDENCY", "environment", "non_device_host_tool_missing", "unknown"
    if any(
        tok in low
        for tok in (
            "cannot determine npu occupancy",
            " exited ",
            " failed:",
        )
    ):
        return "DEVICE", "infra", "probe_unavailable", "unknown"
    return "DEVICE", "infra", "device_unavailable", "unknown"


def _classify_device_runtime_cause(
    exc: device_runtime.DeviceRuntimeError,
    health: dict[str, Any] | None = None,
) -> str | None:
    """Derive a confirmed failoverCause from a DeviceRuntimeError and health snapshot."""
    if isinstance(health, dict) and isinstance(health.get("abort"), dict):
        abort_kind = str(health["abort"].get("kind") or "").strip().lower()
        if abort_kind:
            return abort_kind
    explicit_cause = getattr(exc, "failover_cause", None)
    if explicit_cause:
        return str(explicit_cause).strip().lower()
    if exc.occupancy == "quarantined":
        return "device_quarantined"
    if isinstance(exc.occupancy, str) and exc.occupancy.startswith("shared("):
        return "external_occupancy"
    msg = str(exc).lower()
    if "smi tool not found" in msg:
        return "non_device_host_tool_missing"
    if exc.category == "occupancy":
        if "did not open" in msg or "lease" in msg:
            return "device_lease_busy"
        if "busy" in msg:
            return "external_occupancy"
        return "occupancy_unknown"
    if exc.category == "infra":
        if "no ascend npu mapped" in msg:
            return "device_missing"
        if any(
            tok in msg
            for tok in (
                "cannot determine npu occupancy",
                " exited ",
                " failed:",
            )
        ):
            return "probe_unavailable"
        return "device_unavailable"
    return None


def _die(code: int, message: str) -> NoReturn:
    print(f"{PROG}: {message}", file=sys.stderr)
    raise SystemExit(code)


def _emit_config_observation(category: str, detail: str) -> None:
    clean = " ".join(str(detail).split())[:300] or "configuration check failed"
    payload = json.dumps({"category": category, "detail": clean}, ensure_ascii=True)
    print(f"AGENT_GATES_CONFIG:{payload}", file=sys.stderr)


def _compact_health_monitoring(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return str(raw)[:400] if isinstance(raw, str) else raw
    compact: dict[str, Any] = {"truncated": True}
    for key in ("outcome", "mode", "device", "npuId", "health", "occupancy"):
        if key in raw:
            compact[key] = raw[key]
    if isinstance(raw.get("unknownSignals"), list):
        compact["unknownSignals"] = [str(x)[:120] for x in raw["unknownSignals"][:16]]
    if isinstance(raw.get("abort"), dict):
        abort = raw["abort"]
        compact_abort: dict[str, Any] = {}
        for key in ("kind", "occupancy", "phase"):
            if key in abort:
                compact_abort[key] = abort[key]
        if "reason" in abort:
            compact_abort["reason"] = str(abort["reason"])[:300]
        compact["abort"] = compact_abort
    if isinstance(raw.get("cleanup"), dict):
        cleanup = raw["cleanup"]
        compact_cleanup: dict[str, Any] = {}
        for key in ("outcome", "workerJoined", "incomplete"):
            if key in cleanup:
                compact_cleanup[key] = cleanup[key]
        if isinstance(cleanup.get("surviving"), list):
            compact_cleanup["surviving"] = cleanup["surviving"][:16]
        if isinstance(cleanup.get("quarantine"), dict):
            q = cleanup["quarantine"]
            compact_q = {k: q[k] for k in ("written", "path", "reason") if k in q}
            if isinstance(compact_q.get("reason"), str):
                compact_q["reason"] = compact_q["reason"][:200]
            compact_cleanup["quarantine"] = compact_q
        compact["cleanup"] = compact_cleanup
    return compact


def _compact_device_window(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    keys = (
        "resource",
        "path",
        "startedAt",
        "releasedAt",
        "occupancy",
        "waited",
        "heldSeconds",
        "probeSeconds",
        "warmupSeconds",
        "notOpened",
    )
    return {k: raw[k] for k in keys if k in raw}


def _emit_json(payload: dict[str, Any]) -> None:
    def _encode(data: dict[str, Any]) -> str:
        return json.dumps(data, ensure_ascii=True, allow_nan=False)

    text = _encode(payload)
    if len(text.encode("utf-8")) <= MAX_STDOUT_BYTES:
        print(text, flush=True)
        return

    trimmed = dict(payload)
    for key in ("probeSummary", "doctorDetail", "error", "pytestSummary"):
        if isinstance(trimmed.get(key), str) and len(trimmed[key]) > 800:
            trimmed[key] = trimmed[key][:800] + "...<truncated>"
    if isinstance(trimmed.get("healthMonitoring"), dict):
        hm_encoded = _encode(trimmed["healthMonitoring"])
        if len(hm_encoded.encode("utf-8")) > 4000:
            trimmed["healthMonitoring"] = _compact_health_monitoring(trimmed["healthMonitoring"])
    text = _encode(trimmed)
    if len(text.encode("utf-8")) <= MAX_STDOUT_BYTES:
        print(text, flush=True)
        return

    minimal = {
        k: trimmed[k]
        for k in (
            "route",
            "exitCodeZero",
            "numericalFailurePreserved",
            "numericalOk",
            "error",
            "errorCategory",
            "failoverCause",
            "deviceInfraCause",
            "deviceOccupancy",
            "deviceWindow",
            "windowOpened",
            "windowReleased",
            "occupancyRecorded",
            "healthMonitoring",
            "testsCollected",
            "testsPassed",
            "testsSkipped",
            "testsFailed",
            "testsCollectedPositive",
            "notAllSkipped",
            "cannNotLoaded",
            "noNpuLease",
            "doctorCpuPassed",
            "doctorStrictPassed",
            "upstreamLockVerified",
            "simplerPatchVerified",
            "simplerBuildVerified",
            "ptoasVerified",
            "loadedRuntimeVerified",
            "noCannShadowing",
            "probePassed",
            "logFiles",
        )
        if k in trimmed
    }
    if "healthMonitoring" in minimal:
        minimal["healthMonitoring"] = _compact_health_monitoring(minimal["healthMonitoring"])
    text = _encode(minimal)
    if len(text.encode("utf-8")) <= MAX_STDOUT_BYTES:
        print(text, flush=True)
        return

    if "deviceWindow" in minimal:
        minimal["deviceWindow"] = _compact_device_window(minimal["deviceWindow"])
    if isinstance(minimal.get("error"), str) and len(minimal["error"]) > 400:
        minimal["error"] = minimal["error"][:400] + "...<truncated>"
    text = _encode(minimal)
    if len(text.encode("utf-8")) <= MAX_STDOUT_BYTES:
        print(text, flush=True)
        return

    minimal.pop("logFiles", None)
    if "healthMonitoring" in minimal:
        hm = minimal["healthMonitoring"]
        if isinstance(hm, dict):
            tiny_hm: dict[str, Any] = {"truncated": True}
            if "outcome" in hm:
                tiny_hm["outcome"] = hm["outcome"]
            if isinstance(hm.get("abort"), dict) and "kind" in hm["abort"]:
                tiny_hm["abort"] = {"kind": hm["abort"]["kind"]}
            minimal["healthMonitoring"] = tiny_hm
        else:
            minimal["healthMonitoring"] = {"truncated": True}
    print(_encode(minimal), flush=True)


def _parse_env_file(text: str, path: Path) -> dict[str, str]:
    """Parse strict NAME=value lines without shell execution or expansion."""
    values: dict[str, str] = {}
    for number, raw in enumerate(str(text).splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGN.match(line)
        if match is None:
            raise BridgeError(
                f"{path}: line {number} is not a NAME=value assignment: {raw!r}",
                config_category="CONFIG",
            )
        key, value = match.group(1), match.group(2).strip()
        if key in NOT_MACHINE_KEYS:
            raise BridgeError(
                f"{path}: line {number} sets {key}, which is a launch value, "
                "not machine configuration",
                config_category="CONFIG",
            )
        if key not in ALLOWED_KEYS:
            raise BridgeError(
                f"{path}: line {number} sets unknown key {key!r}; "
                f"allowed keys are {', '.join(sorted(ALLOWED_KEYS))}",
                config_category="CONFIG",
            )
        if key in values:
            raise BridgeError(
                f"{path}: line {number} sets {key} a second time",
                config_category="CONFIG",
            )
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        elif value[:1] in ('"', "'") or value[-1:] in ('"', "'"):
            raise BridgeError(
                f"{path}: line {number} has an unbalanced quote in {raw!r}",
                config_category="CONFIG",
            )
        values[key] = value
    return values


def default_env_file() -> Path | None:
    candidate = ADAPTER_DIR / "env.sh"
    return candidate if candidate.is_file() else None


def resolved_env_file() -> Path:
    explicit = (os.environ.get("AIL_NPU_ENV_FILE") or "").strip()
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            raise BridgeError(
                f"AIL_NPU_ENV_FILE must be an absolute path: {explicit!r}",
                config_category="CONFIG",
            )
        if path.is_symlink() or not path.is_file():
            raise BridgeError(
                f"AIL_NPU_ENV_FILE must be an existing regular non-symlink file: {explicit!r}",
                config_category="CONFIG",
            )
        return path.resolve()
    found = default_env_file()
    if found is None:
        raise BridgeError(
            f"no machine file: set AIL_NPU_ENV_FILE or create {ADAPTER_DIR / 'env.sh'}",
            config_category="CONFIG",
        )
    if found.is_symlink():
        raise BridgeError(
            f"machine file must not be a symlink: {found}",
            config_category="CONFIG",
        )
    return found.resolve()


def machine_values() -> dict[str, str]:
    path = resolved_env_file()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BridgeError(f"cannot read {path}: {exc}", config_category="CONFIG") from exc
    values = _parse_env_file(text, path)
    for name in sorted(os.environ):
        if not name.startswith("AIL_NPU_") or name in NOT_MACHINE_KEYS:
            continue
        if name not in ALLOWED_KEYS:
            raise BridgeError(
                f"{name} is exported but is not a machine-file key",
                config_category="CONFIG",
            )
        if name not in values:
            raise BridgeError(
                f"{name} is exported in shell but absent from {path}",
                config_category="CONFIG",
            )
        if os.environ[name] != values[name]:
            raise BridgeError(
                f"{name} export disagrees with {path}",
                config_category="CONFIG",
            )
    return values


def build_subdir(values: dict[str, str] | None = None) -> str:
    if values is None:
        values = machine_values()
    if "AIL_NPU_BUILD_SUBDIR" in values:
        raw = values["AIL_NPU_BUILD_SUBDIR"].strip()
        if not raw:
            raise BridgeError("AIL_NPU_BUILD_SUBDIR is set but empty", config_category="CONFIG")
        if not _SAFE_BUILD_SUBDIR.fullmatch(raw) or raw in {".", ".."}:
            raise BridgeError(
                f"AIL_NPU_BUILD_SUBDIR must be a plain directory name: {raw!r}",
                config_category="CONFIG",
            )
        return raw
    return "build"


def _source_root() -> Path:
    return Path.cwd().resolve()


def _require_key(values: dict[str, str], key: str, *, category: str = "CONFIG") -> str:
    val = (values.get(key) or "").strip()
    if not val:
        raise BridgeError(f"{key} is required in machine configuration", config_category=category)
    return val


def _require_abs_file(
    raw: str,
    key: str,
    *,
    executable: bool = False,
    category: str = "DEPENDENCY",
    follow_symlinks: bool = True,
) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        raise BridgeError(f"{key} must be an absolute path: {raw!r}", config_category="CONFIG")
    if not p.is_file():
        raise BridgeError(f"{key} file does not exist: {raw}", config_category=category)
    if executable and not os.access(p, os.X_OK):
        raise BridgeError(f"{key} is not executable: {raw}", config_category=category)
    return p.resolve() if follow_symlinks else Path(os.path.abspath(p))


def _require_abs_dir(
    raw: str,
    key: str,
    *,
    category: str = "DEPENDENCY",
    follow_symlinks: bool = True,
) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        raise BridgeError(f"{key} must be an absolute path: {raw!r}", config_category="CONFIG")
    if not p.is_dir():
        raise BridgeError(f"{key} directory does not exist: {raw}", config_category=category)
    return p.resolve() if follow_symlinks else Path(os.path.abspath(p))


def _resolve_evidence_dir(values: dict[str, str], source_root: Path) -> Path | None:
    raw = (values.get("AIL_NPU_EVIDENCE_DIR") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        raise BridgeError(
            f"AIL_NPU_EVIDENCE_DIR must be an absolute path: {raw!r}",
            config_category="CONFIG",
        )
    resolved = p.resolve()
    if resolved == source_root or resolved.is_relative_to(source_root):
        raise BridgeError(
            f"AIL_NPU_EVIDENCE_DIR must be outside source root ({source_root}): {resolved}",
            config_category="CONFIG",
        )
    return resolved


def load_upstream_lock(source_root: Path) -> dict[str, Any]:
    lock_path = source_root / "upstream.lock"
    if not lock_path.is_file():
        raise BridgeError(
            f"missing upstream.lock in source root: {lock_path}",
            config_category="DEPENDENCY",
        )
    try:
        with lock_path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise BridgeError(
            f"invalid upstream.lock ({lock_path}): {exc}",
            config_category="CONFIG",
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("components"), dict):
        raise BridgeError(
            f"upstream.lock missing [components] table: {lock_path}",
            config_category="CONFIG",
        )
    return data


def require_device() -> str:
    raw = (os.environ.get("AIL_NPU_DEVICE_ID") or "").strip()
    if not re.fullmatch(r"[0-9]+", raw):
        raise BridgeError(
            "AIL_NPU_DEVICE_ID must be set to a nonnegative integer device id",
            config_category="DEVICE",
            error_category="environment",
        )
    return str(int(raw))


def exclusive_requested() -> bool:
    return (os.environ.get("AIL_NPU_REQUIRE_EXCLUSIVE_DEVICE") or "").strip() == "1"


def _validate_base_config(values: dict[str, str], source_root: Path) -> dict[str, Any]:
    build_subdir(values)
    py_path = _require_abs_file(
        _require_key(values, "AIL_NPU_PYTHON", category="CONFIG"),
        "AIL_NPU_PYTHON",
        executable=True,
        category="DEPENDENCY",
        follow_symlinks=False,
    )
    ev_dir = _resolve_evidence_dir(values, source_root)
    lock_data = load_upstream_lock(source_root)
    for key, is_dir in (
        ("AIL_NPU_CANN_SETUP", False),
        ("AIL_NPU_DEPS_DIR", True),
        ("AIL_NPU_PTOAS_ROOT", True),
    ):
        raw = (values.get(key) or "").strip()
        if raw:
            if is_dir:
                _require_abs_dir(raw, key, category="DEPENDENCY", follow_symlinks=(key != "AIL_NPU_PTOAS_ROOT"))
            else:
                _require_abs_file(raw, key, category="DEPENDENCY")
    return {
        "python": py_path,
        "evidence_dir": ev_dir,
        "lock": lock_data,
    }


def _validate_build_config(
    values: dict[str, str],
    source_root: Path,
    *,
    allow_missing_ptoas_if_venv: bool = False,
) -> dict[str, Any]:
    cfg = _validate_base_config(values, source_root)
    deps_dir = _require_abs_dir(
        _require_key(values, "AIL_NPU_DEPS_DIR", category="DEPENDENCY"),
        "AIL_NPU_DEPS_DIR",
        category="DEPENDENCY",
    )
    ptoas_root = _require_abs_dir(
        _require_key(values, "AIL_NPU_PTOAS_ROOT", category="DEPENDENCY"),
        "AIL_NPU_PTOAS_ROOT",
        category="DEPENDENCY",
        follow_symlinks=False,
    )
    cann_setup = _require_abs_file(
        _require_key(values, "AIL_NPU_CANN_SETUP", category="DEPENDENCY"),
        "AIL_NPU_CANN_SETUP",
        category="DEPENDENCY",
    )
    patch_file = ADAPTER_DIR / PATCH_REL_PATH
    if patch_file.is_symlink() or not patch_file.is_file():
        raise BridgeError(
            f"missing tracked Simpler CANN 9.3.0 patch: {patch_file}",
            config_category="DEPENDENCY",
        )
    ptoas_exe = _find_ptoas_exe(ptoas_root)
    venv_root = Path(os.path.abspath(cfg["python"].parent.parent))
    if ptoas_exe is None:
        if allow_missing_ptoas_if_venv and ptoas_root == venv_root:
            _verify_ptoas_wheel(deps_dir, cfg["lock"])
        else:
            raise BridgeError(
                f"ptoas executable not found under AIL_NPU_PTOAS_ROOT={ptoas_root}",
                config_category="DEPENDENCY",
            )
    cfg.update({
        "deps_dir": deps_dir,
        "ptoas_root": ptoas_root,
        "ptoas_exe": ptoas_exe,
        "cann_setup": cann_setup,
        "patch_file": patch_file,
    })
    return cfg


def _validate_device_config(values: dict[str, str], source_root: Path) -> dict[str, Any]:
    cfg = _validate_build_config(values, source_root)
    device = require_device()
    exclusive = exclusive_requested()
    try:
        ready = adapter_runtime.check_device_ready(int(device), exclusive=exclusive)
    except adapter_runtime.BlockedEnv as exc:
        msg = str(exc)
        cfg_cat, err_cat, cause, occ = _classify_blocked_env_message(msg)
        raise BridgeError(
            msg,
            config_category=cfg_cat,
            error_category=err_cat,
            failover_cause=cause,
            device_occupancy=occ,
        ) from exc
    cfg["device"] = device
    cfg["exclusive"] = exclusive
    cfg["device_ready"] = ready
    return cfg


def _resolve_weights_dir(source_root: Path, deps_dir: Path | None) -> Path | None:
    for var in ("AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR"):
        raw = (os.environ.get(var) or "").strip()
        if raw:
            cand = Path(raw)
            if cand.is_dir():
                return cand.resolve()
    if deps_dir is not None:
        cand = deps_dir.parent / ".ail_weights" / "qwen3_8_27b"
        if cand.is_dir():
            return cand.resolve()
    resolved_src = source_root.resolve()
    for ancestor in (resolved_src.parent, resolved_src.parent.parent, resolved_src.parent.parent.parent):
        cand = ancestor / ".ail_weights" / "qwen3_8_27b"
        if cand.is_dir():
            return cand.resolve()
    return None


def _require_full_64l_weights(source_root: Path, deps_dir: Path | None) -> Path:
    weights_dir = _resolve_weights_dir(source_root, deps_dir)
    if weights_dir is None:
        raise BridgeError(
            "Full 64-layer Qwen3.8-27B weights directory not found (checked AIL_FULL_WEIGHTS_DIR/"
            "AIL_GDN_WEIGHTS_DIR/AIL_WEIGHTS_DIR, deps_dir parent, and source_root ancestors)",
            config_category="CONFIG",
        )
    required = [
        "p2_1_text_inventory_manifest.json",
        "embed_tokens.pt",
        "final_norm.pt",
        "lm_head.pt",
    ]
    missing = [name for name in required if not (weights_dir / name).is_file()]
    has_l0 = (weights_dir / "layer0.pt").is_file() or all(
        (weights_dir / name).is_file()
        for name in ("linear_attn_layer0.pt", "layer0_norms.pt", "layer0_mlp.pt")
    )
    if not has_l0:
        missing.append("layer0.pt or (linear_attn_layer0.pt, layer0_norms.pt, layer0_mlp.pt)")
    missing.extend(f"layer{idx}.pt" for idx in range(1, 64) if not (weights_dir / f"layer{idx}.pt").is_file())
    if missing:
        preview = ", ".join(missing[:5])
        suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise BridgeError(
            f"Full 64-layer weights incomplete in {weights_dir}: missing {preview}{suffix}",
            config_category="CONFIG",
        )
    return weights_dir


def _validate_model_config(values: dict[str, str], source_root: Path) -> dict[str, Any]:
    cfg = _validate_device_config(values, source_root)
    cfg["weights_dir"] = _require_full_64l_weights(source_root, cfg["deps_dir"])
    return cfg


def _find_ptoas_exe(ptoas_root: Path) -> Path | None:
    for rel in ("bin/ptoas", "ptoas", "ptoas.sh"):
        cand = ptoas_root / rel
        if cand.is_file() and os.access(cand, os.X_OK):
            return Path(os.path.abspath(cand))
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _query_venv_site(python_exe: Path) -> Path:
    proc = subprocess.run(
        [str(python_exe), "-c", 'import sysconfig; print(sysconfig.get_paths()["purelib"])'],
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"},
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise BridgeError(
            f"failed to query purelib for {python_exe}: {(proc.stderr or proc.stdout).strip()}",
            config_category="DEPENDENCY",
        )
    return Path(proc.stdout.strip()).resolve()


@contextmanager
def _run_scratch_dir(
    evidence_dir: Path | None,
    route: str,
) -> Iterator[tuple[Path, bool]]:
    if evidence_dir is not None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = (
            evidence_dir
            / "gate_runs"
            / f"{route}_{stamp}_{os.getpid()}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "tmp").mkdir(exist_ok=True)
        (run_dir / "pypto_build").mkdir(exist_ok=True)
        yield run_dir, True
        return
    with tempfile.TemporaryDirectory(prefix=f"ail_npu_{route}_") as td:
        run_dir = Path(td)
        (run_dir / "tmp").mkdir(exist_ok=True)
        (run_dir / "pypto_build").mkdir(exist_ok=True)
        yield run_dir, False


def _parse_pytest_counts(output: str) -> dict[str, int]:
    clean = _ANSI_RE.sub("", output)
    passed = skipped = failed = errors = xfailed = xpassed = 0
    matched_summary = False
    for line in reversed(clean.splitlines()):
        low = line.strip().lower()
        if not any(tok in low for tok in ("passed", "failed", "skipped", "error", "xfailed", "xpassed")):
            continue
        if " in " not in low and not low.startswith("="):
            continue
        for label, target in (
            ("passed", "p"),
            ("skipped", "s"),
            ("failed", "f"),
            ("errors?", "e"),
            ("xfailed", "xf"),
            ("xpassed", "xp"),
        ):
            m = re.search(rf"\b(\d+)\s+{label}\b", low)
            if m:
                matched_summary = True
                val = int(m.group(1))
                if target == "p":
                    passed = val
                elif target == "s":
                    skipped = val
                elif target == "f":
                    failed = val
                elif target == "e":
                    errors = val
                elif target == "xf":
                    xfailed = val
                elif target == "xp":
                    xpassed = val
        if matched_summary:
            break

    total_failed = failed + errors
    collected = passed + skipped + total_failed + xfailed + xpassed
    if not matched_summary:
        col_match = re.search(r"collected\s+(\d+)\s+items?", clean)
        if col_match:
            collected = int(col_match.group(1))
        if re.search(r"\bERROR\b", clean):
            total_failed = max(total_failed, 1)
    return {
        "testsCollected": collected,
        "testsPassed": passed,
        "testsSkipped": skipped,
        "testsFailed": total_failed,
    }


def _git_head(repo_path: Path, label: str) -> str:
    if not repo_path.is_dir():
        raise BridgeError(
            f"missing upstream repository for {label}: {repo_path}",
            config_category="DEPENDENCY",
        )
    proc = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise BridgeError(
            f"failed to read git HEAD for {label} ({repo_path}): {(proc.stderr or proc.stdout).strip()}",
            config_category="DEPENDENCY",
        )
    return proc.stdout.strip()


def _git_clean_status(repo_path: Path, label: str) -> list[str]:
    cmd = ["git", "-C", str(repo_path), "status", "--porcelain"]
    if label == "pypto":
        cmd.append("--ignore-submodules=dirty")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise BridgeError(
            f"failed to read git status for {label} ({repo_path}): {(proc.stderr or proc.stdout).strip()}",
            config_category="DEPENDENCY",
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if label == "pypto" and (repo_path / "runtime" / ".git").exists():
        lines = [line for line in lines if line.strip() != "?? runtime/"]
    return lines


def _verify_upstream_commits(deps_dir: Path, lock_data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    components = lock_data["components"]
    repo_map = {
        "pypto": deps_dir / "pypto",
        "simpler": deps_dir / "pypto" / "runtime",
        "pto_isa": deps_dir / "pypto" / "runtime" / "build" / "pto-isa",
        "pypto_lib": deps_dir / "pypto-lib",
    }
    observed: dict[str, dict[str, Any]] = {}
    all_ok = True
    mismatches: list[str] = []
    dirty_errors: list[str] = []
    for name, repo_path in repo_map.items():
        comp = components.get(name) or {}
        expected = comp.get("commit")
        actual = _git_head(repo_path, name)
        match = (actual == expected) if isinstance(expected, str) and expected else True
        if not match:
            all_ok = False
            mismatches.append(f"{name}: expected {expected}, found {actual}")
        clean = True
        dirty_lines: list[str] = []
        if name in {"pypto", "pto_isa", "pypto_lib"}:
            dirty_lines = _git_clean_status(repo_path, name)
            clean = not dirty_lines
            if not clean:
                all_ok = False
                dirty_errors.append(f"{name}: dirty working tree ({dirty_lines[:5]})")
        observed[name] = {
            "path": str(repo_path),
            "expected": expected,
            "actual": actual,
            "matches": match,
            "clean": clean,
        }
    if mismatches:
        raise BridgeError(
            "upstream.lock commit mismatch: " + "; ".join(mismatches),
            config_category="DEPENDENCY",
        )
    if dirty_errors:
        raise BridgeError(
            "upstream repository must be clean: " + "; ".join(dirty_errors),
            config_category="DEPENDENCY",
        )
    return observed, all_ok


def _verify_or_apply_simpler_patch(
    simpler_root: Path,
    patch_file: Path,
    *,
    allow_apply: bool,
) -> dict[str, Any]:
    patch_sha = _sha256_file(patch_file)
    patch_text = patch_file.read_text(encoding="utf-8")
    target_file = simpler_root / SIMPLER_PATCH_TARGET_REL
    if not target_file.is_file():
        raise BridgeError(
            f"Simpler patch target missing: {target_file}",
            config_category="DEPENDENCY",
        )

    rev = subprocess.run(
        ["git", "-C", str(simpler_root), "apply", "--reverse", "--check", str(patch_file)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    status_proc = subprocess.run(
        ["git", "-C", str(simpler_root), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    dirty_lines = [line.strip() for line in status_proc.stdout.splitlines() if line.strip()]
    expected_dirty = f"M {SIMPLER_PATCH_TARGET_REL.as_posix()}"

    if rev.returncode == 0:
        diff_proc = subprocess.run(
            ["git", "-C", str(simpler_root), "diff", "--", SIMPLER_PATCH_TARGET_REL.as_posix()],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        def _diff_changes(raw_diff: str) -> list[str]:
            return [
                line
                for line in raw_diff.splitlines()
                if line.startswith(("-", "+")) and not line.startswith(("---", "+++"))
            ]

        if (
            diff_proc.returncode != 0
            or diff_proc.stdout.count("@@ ") != patch_text.count("@@ ")
            or _diff_changes(diff_proc.stdout) != _diff_changes(patch_text)
        ):
            raise BridgeError(
                f"Simpler target diff does not match pinned patch {patch_file}",
                config_category="DEPENDENCY",
            )
        unexpected = [line for line in dirty_lines if line != expected_dirty]
        if unexpected:
            raise BridgeError(
                f"Unexpected dirty tracked files in Simpler checkout: {unexpected}",
                config_category="DEPENDENCY",
            )
        return {
            "patchPath": str(patch_file),
            "patchSha256": patch_sha,
            "targetFile": str(target_file),
            "targetFileSha256": _sha256_file(target_file),
            "status": "already_applied",
            "appliedNow": False,
            "verified": True,
        }

    if dirty_lines:
        raise BridgeError(
            f"Simpler checkout has dirty files without matching patch: {dirty_lines}",
            config_category="DEPENDENCY",
        )

    fwd = subprocess.run(
        ["git", "-C", str(simpler_root), "apply", "--check", str(patch_file)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if fwd.returncode != 0:
        raise BridgeError(
            f"Pinned Simpler CANN 9.3.0 patch failed check: {(fwd.stderr or fwd.stdout).strip()}",
            config_category="DEPENDENCY",
        )
    if not allow_apply:
        raise BridgeError(
            "Simpler CANN 9.3.0 patch is not applied; run ail-npu-build first",
            config_category="DEPENDENCY",
        )

    apply_proc = subprocess.run(
        ["git", "-C", str(simpler_root), "apply", str(patch_file)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if apply_proc.returncode != 0:
        raise BridgeError(
            f"Failed to apply Simpler CANN 9.3.0 patch: {(apply_proc.stderr or apply_proc.stdout).strip()}",
            config_category="DEPENDENCY",
        )
    return {
        "patchPath": str(patch_file),
        "patchSha256": patch_sha,
        "targetFile": str(target_file),
        "targetFileSha256": _sha256_file(target_file),
        "status": "applied",
        "appliedNow": True,
        "verified": True,
    }


def _check_simpler_build_state(
    deps_dir: Path,
    lock_data: dict[str, Any],
    simpler_commit: str,
    pto_isa_commit: str,
) -> dict[str, Any]:
    simpler_root = deps_dir / "pypto" / "runtime"
    simpler_comp = lock_data["components"].get("simpler") or {}
    expected_json_sha = simpler_comp.get("pto_isa_build_json_sha256")
    expected_stamp = simpler_comp.get("built_commit_stamp")
    expected_runtimes = [str(x) for x in (simpler_comp.get("built_runtimes") or [])]

    build_json_path = simpler_root / "build" / "lib" / "pto_isa_build.json"
    reasons: list[str] = []
    actual_json_sha = None
    parsed_json: dict[str, Any] | None = None
    if not build_json_path.is_file():
        reasons.append(f"missing {build_json_path}")
    else:
        actual_json_sha = _sha256_file(build_json_path)
        if isinstance(expected_json_sha, str) and expected_json_sha and actual_json_sha != expected_json_sha:
            reasons.append(
                f"pto_isa_build.json sha256 mismatch: expected {expected_json_sha}, found {actual_json_sha}"
            )
        try:
            raw = json.loads(build_json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                parsed_json = raw
            else:
                reasons.append("pto_isa_build.json is not a JSON object")
        except (OSError, json.JSONDecodeError) as exc:
            reasons.append(f"failed to parse pto_isa_build.json: {exc}")

    if isinstance(expected_stamp, str) and expected_stamp and simpler_commit != expected_stamp:
        reasons.append(f"built_commit_stamp mismatch: expected {expected_stamp}, found {simpler_commit}")

    if parsed_json is not None and pto_isa_commit:
        if parsed_json.get("actual_checkout_commit") != pto_isa_commit:
            reasons.append(
                "pto_isa_build.json actual_checkout_commit mismatch: "
                f"expected {pto_isa_commit}, found {parsed_json.get('actual_checkout_commit')}"
            )

    rt_artifacts = (
        parsed_json.get("runtime_artifacts", {})
        if isinstance(parsed_json, dict)
        else {}
    )
    runtimes_info: dict[str, dict[str, Any]] = {}
    for rt in expected_runtimes:
        so_path = simpler_root / "build" / "lib" / "a5" / "onboard" / rt / "libhost_runtime.so"
        in_json = isinstance(rt_artifacts, dict) and f"a5/onboard/{rt}" in rt_artifacts
        so_ok = so_path.is_file()
        if not so_ok:
            reasons.append(f"missing {so_path}")
        if parsed_json is not None and not in_json:
            reasons.append(f"runtime {rt} missing from pto_isa_build.json")
        runtimes_info[rt] = {
            "libhostRuntimePath": str(so_path),
            "exists": so_ok,
            "inPtoIsaBuildJson": in_json,
        }

    return {
        "ok": not reasons,
        "reasons": reasons,
        "ptoIsaBuildJsonPath": str(build_json_path),
        "ptoIsaBuildJsonSha256": actual_json_sha,
        "expectedPtoIsaBuildJsonSha256": expected_json_sha,
        "builtCommitStamp": expected_stamp,
        "simplerHead": simpler_commit,
        "builtRuntimes": runtimes_info,
    }


def _verify_ptoas_wheel(deps_dir: Path, lock_data: dict[str, Any]) -> dict[str, Any]:
    ptoas_comp = lock_data["components"].get("ptoas") or {}
    wheel_name = ptoas_comp.get("artifact_name")
    expected_sha = ptoas_comp.get("artifact_sha256")
    if not isinstance(wheel_name, str) or not wheel_name:
        raise BridgeError("upstream.lock missing components.ptoas.artifact_name", config_category="CONFIG")
    wheel_path = deps_dir / wheel_name
    if not wheel_path.is_file():
        raise BridgeError(f"missing ptoas wheel: {wheel_path}", config_category="DEPENDENCY")
    actual_sha = _sha256_file(wheel_path)
    matches = (actual_sha == expected_sha) if isinstance(expected_sha, str) and expected_sha else True
    if not matches:
        raise BridgeError(
            f"ptoas wheel sha256 mismatch ({wheel_name}): expected {expected_sha}, found {actual_sha}",
            config_category="DEPENDENCY",
        )
    return {
        "wheelPath": str(wheel_path),
        "sha256": actual_sha,
        "expectedSha256": expected_sha,
        "matches": matches,
        "expectedCliVersion": ptoas_comp.get("cli_version_output"),
    }


def _anti_shadowing_exports_bash(
    *,
    ail_python: Path,
    venv_site: Path,
    source_root: Path,
    deps_dir: Path,
    cann_setup: Path,
    ptoas_root: Path,
    ptoas_exe: Path | None = None,
    evidence_dir: Path | None,
    pypto_build_dir: Path,
    run_tmp: Path,
    device_id: str | None = None,
) -> list[str]:
    venv_bin = ail_python.parent
    resolved_ptoas_exe = ptoas_exe if ptoas_exe is not None else _find_ptoas_exe(ptoas_root)
    path_entries = [str(venv_bin)]
    if resolved_ptoas_exe is not None and resolved_ptoas_exe.parent != venv_bin:
        path_entries.append(str(resolved_ptoas_exe.parent))
    path_prefix = os.pathsep.join(path_entries)
    qwen_gdn_dir = deps_dir / "pypto-lib" / "models" / "qwen3_8_27b"
    pypto_lib_dir = deps_dir / "pypto-lib"
    py_path_entries = [str(source_root), str(venv_site)]
    if qwen_gdn_dir.is_dir():
        py_path_entries.append(str(qwen_gdn_dir))
    if pypto_lib_dir.is_dir():
        py_path_entries.append(str(pypto_lib_dir))
    py_path_str = os.pathsep.join(py_path_entries)

    lines = [
        "set -euo pipefail",
        "export PYTHONNOUSERSITE=1",
        "export PYTHONDONTWRITEBYTECODE=1",
        'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
        'export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"',
        "set +u",
        f"source {shlex.quote(str(cann_setup))}",
        "set -u",
        f"export PATH={shlex.quote(path_prefix)}:$PATH",
        f'export PYTHONPATH={shlex.quote(py_path_str)}${{PYTHONPATH:+:$PYTHONPATH}}',
        f"export AIL_PYTHON={shlex.quote(str(ail_python))}",
        f"export AIL_CANN_SETUP={shlex.quote(str(cann_setup))}",
        f"export AIL_DEPS_DIR={shlex.quote(str(deps_dir))}",
        f"export PTOAS_ROOT={shlex.quote(str(ptoas_root))}",
        f"export PYPTO_PROG_BUILD_DIR={shlex.quote(str(pypto_build_dir))}",
        f"export TMPDIR={shlex.quote(str(run_tmp))}",
        f"export TEMP={shlex.quote(str(run_tmp))}",
        f"export TMP={shlex.quote(str(run_tmp))}",
    ]
    if evidence_dir is not None:
        lines.append(f"export AIL_EVIDENCE_DIR={shlex.quote(str(evidence_dir))}")
    weights_dir = _resolve_weights_dir(source_root, deps_dir)
    if weights_dir is not None:
        lines.extend([
            f"export AIL_FULL_WEIGHTS_DIR={shlex.quote(str(weights_dir))}",
            f"export AIL_GDN_WEIGHTS_DIR={shlex.quote(str(weights_dir))}",
            f"export AIL_WEIGHTS_DIR={shlex.quote(str(weights_dir))}",
        ])
    if device_id is not None:
        lines.extend([
            f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(device_id)}",
            "export AIL_LOGICAL_DEVICE_ID=0",
            f"export AIL_VISIBLE_DEVICES={shlex.quote(device_id)}",
        ])
    else:
        lines.append("export ASCEND_RT_VISIBLE_DEVICES=''")
    return lines


def _stack_spec_json(lock_data: dict[str, Any], deps_dir: Path) -> str:
    py_tbl = lock_data.get("python") or {}
    ptoas_tbl = lock_data["components"].get("ptoas") or {}
    return json.dumps({
        "pythonVersion": py_tbl.get("version"),
        "torchVersion": py_tbl.get("torch"),
        "ptoasCliVersion": ptoas_tbl.get("cli_version_output"),
        "depsDir": str(deps_dir),
    })


def _strip_cann_from_path_var(raw: str, ascend_home: str | None) -> str:
    if not raw:
        return ""
    ascend_resolved = Path(ascend_home).resolve() if ascend_home else None
    kept: list[str] = []
    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        norm = entry.replace("\\", "/")
        if "cann-" in norm or "/ascend/" in norm.lower():
            continue
        if ascend_resolved is not None:
            try:
                if Path(entry).resolve().is_relative_to(ascend_resolved):
                    continue
            except OSError:
                pass
        kept.append(entry)
    return os.pathsep.join(kept)


def _clean_base_env(*, strip_cann_paths: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    ascend_home = env.get("ASCEND_HOME_PATH")
    for key in _CANN_ENV_VARS_TO_STRIP:
        env.pop(key, None)
    env.pop("PYTHONPATH", None)
    if strip_cann_paths:
        for path_key in ("PATH", "LD_LIBRARY_PATH"):
            if path_key in env:
                cleaned = _strip_cann_from_path_var(env[path_key], ascend_home)
                if cleaned:
                    env[path_key] = cleaned
                else:
                    env.pop(path_key, None)
    return env


def _run_cpu_route(values: dict[str, str], source_root: Path, timeout: float) -> tuple[int, dict[str, Any]]:
    cfg = _validate_base_config(values, source_root)
    ail_python: Path = cfg["python"]
    ev_dir: Path | None = cfg["evidence_dir"]
    venv_site = _query_venv_site(ail_python)
    venv_bin = ail_python.parent

    with _run_scratch_dir(ev_dir, "cpu") as (run_dir, persistent):
        child_env = _clean_base_env(strip_cann_paths=True)
        base_path = child_env.get("PATH", "")
        child_env["PATH"] = f"{venv_bin}{os.pathsep}{base_path}" if base_path else str(venv_bin)
        child_env["PYTHONPATH"] = str(source_root)
        child_env["PYTHONNOUSERSITE"] = "1"
        child_env["PYTHONDONTWRITEBYTECODE"] = "1"
        child_env["AIL_CANN_SETUP"] = ""
        child_env["ASCEND_RT_VISIBLE_DEVICES"] = ""
        child_env["AIL_PYTHON"] = str(ail_python)
        child_env["PYPTO_PROG_BUILD_DIR"] = str(run_dir / "pypto_build")
        child_env["TMPDIR"] = str(run_dir / "tmp")
        child_env["TEMP"] = str(run_dir / "tmp")
        child_env["TMP"] = str(run_dir / "tmp")
        deps_dir: Path | None = None
        deps_raw = (values.get("AIL_NPU_DEPS_DIR") or "").strip()
        if deps_raw:
            cand_deps = Path(deps_raw)
            if cand_deps.is_dir():
                deps_dir = cand_deps.resolve()
                child_env["AIL_DEPS_DIR"] = str(deps_dir)
        weights_dir = _resolve_weights_dir(source_root, deps_dir)
        if weights_dir is not None:
            child_env["AIL_GDN_WEIGHTS_DIR"] = str(weights_dir)
            child_env["AIL_WEIGHTS_DIR"] = str(weights_dir)
            child_env["AIL_FULL_WEIGHTS_DIR"] = str(weights_dir)
        if ev_dir is not None:
            child_env["AIL_EVIDENCE_DIR"] = str(ev_dir)
        else:
            child_env.pop("AIL_EVIDENCE_DIR", None)

        doctor_proc = subprocess.run(
            [str(ail_python), "-m", "runners.doctor", "--cpu-only", "--json"],
            cwd=str(source_root),
            env=child_env,
            capture_output=True,
            text=True,
            timeout=min(120.0, timeout),
            check=False,
        )
        doctor_report: dict[str, Any] | None = None
        if doctor_proc.stdout.strip():
            try:
                doctor_report = json.loads(doctor_proc.stdout)
            except json.JSONDecodeError:
                doctor_report = None

        doctor_ok = (
            doctor_proc.returncode == 0
            and isinstance(doctor_report, dict)
            and doctor_report.get("overall_status") == "PASS"
            and doctor_report.get("mode") == "cpu_only"
        )
        if persistent:
            (run_dir / "doctor_cpu.json").write_text(doctor_proc.stdout or "", encoding="utf-8")

        cpu_test_dirs = ["tests/unit"]
        for rel_dir in (
            "tests/foundation",
            "tests/p1",
            "tests/p2",
            "tests/e2e/p2",
            "tests/serving",
            "tests/p5",
            "tests/p6",
            "tests/p7",
            "tests/p8",
        ):
            if (source_root / rel_dir).is_dir():
                cpu_test_dirs.append(rel_dir)

        pytest_cmd = [
            str(ail_python),
            "-m",
            "pytest",
            *cpu_test_dirs,
            "-m",
            "not npu",
            "-q",
            "--color=no",
            "-o",
            f"cache_dir={run_dir / 'pytest_cache'}",
            f"--basetemp={run_dir / 'pytest_tmp'}",
        ]
        pytest_proc = subprocess.run(
            pytest_cmd,
            cwd=str(source_root),
            env=child_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        combined = (pytest_proc.stdout or "") + ("\n" + pytest_proc.stderr if pytest_proc.stderr else "")
        if persistent:
            (run_dir / "pytest_cpu.log").write_text(combined, encoding="utf-8")

        counts = _parse_pytest_counts(combined)
        cann_not_loaded = (
            "ASCEND_HOME_PATH" not in child_env
            and child_env.get("AIL_CANN_SETUP") == ""
            and child_env.get("ASCEND_RT_VISIBLE_DEVICES") == ""
        )
        all_ok = (
            doctor_ok
            and pytest_proc.returncode == 0
            and counts["testsFailed"] == 0
            and counts["testsSkipped"] == 0
            and counts["testsCollected"] > 0
        )

        obs: dict[str, Any] = {
            "route": "cpu",
            "exitCodeZero": all_ok,
            "cannNotLoaded": cann_not_loaded,
            "noNpuLease": "AGENT_GATES_DEVICE_LEASE_PATH" not in os.environ,
            "doctorCpuPassed": doctor_ok,
            "doctorExitCode": doctor_proc.returncode,
            "pytestExitCode": pytest_proc.returncode,
            **counts,
            "testsCollectedPositive": counts["testsCollected"] > 0,
            "notAllSkipped": 0 <= counts["testsSkipped"] < counts["testsCollected"],
            "pythonExecutable": str(ail_python),
            "pythonNoUsersite": child_env["PYTHONNOUSERSITE"],
            "logFiles": {
                "runDir": str(run_dir) if persistent else None,
                "doctorJson": str(run_dir / "doctor_cpu.json") if persistent else None,
                "pytestLog": str(run_dir / "pytest_cpu.log") if persistent else None,
            },
        }
        if not all_ok:
            tail = "\n".join(combined.splitlines()[-20:])
            print(f"{PROG}: CPU gate failed (doctor_ok={doctor_ok}, pytest_rc={pytest_proc.returncode})\n{tail}", file=sys.stderr)
        return (0 if all_ok else 1), obs


def _run_build_route(values: dict[str, str], source_root: Path, timeout: float) -> tuple[int, dict[str, Any]]:
    cfg = _validate_build_config(values, source_root, allow_missing_ptoas_if_venv=True)
    ail_python: Path = cfg["python"]
    deps_dir: Path = cfg["deps_dir"]
    ptoas_root: Path = cfg["ptoas_root"]
    cann_setup: Path = cfg["cann_setup"]
    patch_file: Path = cfg["patch_file"]
    ev_dir: Path | None = cfg["evidence_dir"]
    lock_data: dict[str, Any] = cfg["lock"]
    venv_site = _query_venv_site(ail_python)

    commits, commits_ok = _verify_upstream_commits(deps_dir, lock_data)
    simpler_root = deps_dir / "pypto" / "runtime"
    patch_obs = _verify_or_apply_simpler_patch(simpler_root, patch_file, allow_apply=True)
    ptoas_wheel_obs = _verify_ptoas_wheel(deps_dir, lock_data)
    build_state = _check_simpler_build_state(
        deps_dir,
        lock_data,
        commits["simpler"]["actual"],
        commits["pto_isa"]["actual"],
    )

    with _run_scratch_dir(ev_dir, "build") as (run_dir, persistent):
        stack_check_path = run_dir / "stack_check.py"
        stack_check_path.write_text(_LOADED_STACK_CHECK_SCRIPT, encoding="utf-8")
        stack_out_path = run_dir / "stack_check.json"

        bash_lines = _anti_shadowing_exports_bash(
            ail_python=ail_python,
            venv_site=venv_site,
            source_root=source_root,
            deps_dir=deps_dir,
            cann_setup=cann_setup,
            ptoas_root=ptoas_root,
            ptoas_exe=cfg["ptoas_exe"],
            evidence_dir=ev_dir,
            pypto_build_dir=run_dir / "pypto_build",
            run_tmp=run_dir / "tmp",
            device_id=None,
        )

        # Check if editable imports already work without rebuilding; only build
        # build_package_a5 / editable install when missing, stale, or patch was just applied.
        need_simpler_rebuild = bool(patch_obs.get("appliedNow")) or (not build_state["ok"])
        need_ptoas_install = cfg["ptoas_exe"] is None
        rebuilt_now = False
        if not (need_simpler_rebuild and need_ptoas_install):
            probe_lines = list(bash_lines)
            probe_lines.append(
                f"export AIL_GATE_STACK_SPEC={shlex.quote(_stack_spec_json(lock_data, deps_dir))}"
            )
            probe_lines.append(
                f"{shlex.quote(str(ail_python))} {shlex.quote(str(stack_check_path))} > {shlex.quote(str(stack_out_path))}"
            )
            probe_proc = subprocess.run(
                ["/bin/bash", "-c", "\n".join(probe_lines)],
                cwd=str(source_root),
                env=_clean_base_env(),
                capture_output=True,
                text=True,
                timeout=min(180.0, timeout),
                check=False,
            )
            if probe_proc.returncode != 0:
                probe_data: dict[str, Any] = {}
                if stack_out_path.is_file():
                    try:
                        probe_data = json.loads(stack_out_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        probe_data = {}
                probe_errors = [str(e) for e in (probe_data.get("errors") or [])]
                ptoas_failed = (
                    not probe_data
                    or "ptoas" not in (probe_data.get("modules") or {})
                    or probe_data.get("ptoasCliVersion") != ptoas_wheel_obs.get("expectedCliVersion")
                    or any("ptoas" in e.lower() for e in probe_errors)
                )
                other_failed = (
                    not probe_data
                    or "pypto" not in (probe_data.get("modules") or {})
                    or "simpler" not in (probe_data.get("modules") or {})
                    or any(
                        "ptoas" not in e.lower()
                        for e in probe_errors
                    )
                )
                if ptoas_failed:
                    need_ptoas_install = True
                if other_failed or not ptoas_failed:
                    need_simpler_rebuild = True

        build_log_path = run_dir / "build.log"
        if need_simpler_rebuild or need_ptoas_install:
            rebuilt_now = True
            build_lines = list(bash_lines)
            pypto_root = deps_dir / "pypto"
            if need_simpler_rebuild:
                build_lines.extend([
                    "export CMAKE_BUILD_PARALLEL_LEVEL=8",
                    'export SKBUILD_CMAKE_DEFINE="PYPTO_DEBUG_INFO_LEVEL=1;PYPTO_EXTERNAL_BUILD_JOBS=2"',
                    f"{shlex.quote(str(ail_python))} -m pip install --no-build-isolation --no-deps --no-index -e {shlex.quote(str(pypto_root))}",
                    f"{shlex.quote(str(ail_python))} -m pip install --no-build-isolation --no-deps --no-index --config-settings=build.targets=build_package_a5 -e {shlex.quote(str(simpler_root))}",
                ])
            if need_ptoas_install:
                build_lines.append(
                    f"{shlex.quote(str(ail_python))} -m pip install --no-deps --no-index --force-reinstall {shlex.quote(ptoas_wheel_obs['wheelPath'])}"
                )
            build_lines.extend([
                f"export AIL_GATE_STACK_SPEC={shlex.quote(_stack_spec_json(lock_data, deps_dir))}",
                f"{shlex.quote(str(ail_python))} {shlex.quote(str(stack_check_path))} > {shlex.quote(str(stack_out_path))}",
            ])
            build_proc = subprocess.run(
                ["/bin/bash", "-c", "\n".join(build_lines)],
                cwd=str(source_root),
                env=_clean_base_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            combined = (build_proc.stdout or "") + ("\n" + build_proc.stderr if build_proc.stderr else "")
            if persistent:
                build_log_path.write_text(combined, encoding="utf-8")
            build_state = _check_simpler_build_state(
                deps_dir,
                lock_data,
                commits["simpler"]["actual"],
                commits["pto_isa"]["actual"],
            )
            final_rc = build_proc.returncode
        else:
            if persistent:
                build_log_path.write_text("reused prebuilt .ail_deps without rebuild\n", encoding="utf-8")
            final_rc = 0

        loaded_runtime: dict[str, Any] = {}
        if stack_out_path.is_file():
            try:
                loaded_runtime = json.loads(stack_out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded_runtime = {}

        loaded_ok = bool(loaded_runtime.get("loadedRuntimeVerified"))
        no_shadow = bool(loaded_runtime.get("noCannShadowing"))
        simpler_build_ok = bool(build_state["ok"])
        ptoas_ok = bool(ptoas_wheel_obs["matches"]) and (
            loaded_runtime.get("ptoasCliVersion") == ptoas_wheel_obs.get("expectedCliVersion")
        )
        all_ok = (
            final_rc == 0
            and commits_ok
            and bool(patch_obs["verified"])
            and simpler_build_ok
            and ptoas_ok
            and loaded_ok
            and no_shadow
        )
        obs: dict[str, Any] = {
            "route": "build",
            "exitCodeZero": all_ok,
            "upstreamLockVerified": commits_ok,
            "simplerPatchVerified": bool(patch_obs["verified"]),
            "simplerBuildVerified": simpler_build_ok,
            "ptoasVerified": ptoas_ok,
            "loadedRuntimeVerified": loaded_ok,
            "noCannShadowing": no_shadow,
            "rebuiltNow": rebuilt_now,
            "upstreamCommits": commits,
            "simplerPatch": patch_obs,
            "simplerBuild": build_state,
            "ptoasWheel": ptoas_wheel_obs,
            "loadedRuntime": loaded_runtime,
            "logFiles": {
                "runDir": str(run_dir) if persistent else None,
                "buildLog": str(build_log_path) if persistent else None,
            },
        }
        if not all_ok:
            print(
                f"{PROG}: build verification failed (simplerBuild={simpler_build_ok}, "
                f"ptoas={ptoas_ok}, loaded={loaded_ok}, errors={loaded_runtime.get('errors')})",
                file=sys.stderr,
            )
        return (0 if all_ok else 1), obs


def _resolve_gdn_pytest_targets(source_root: Path) -> list[str]:
    targets = ["tests/probes/test_gdn.py"]
    raw_override = (os.environ.get("AIL_P1_PYTEST_TARGET") or "").strip()
    if raw_override:
        resolved_root = source_root.resolve()
        p1_root = (resolved_root / "tests" / "p1").resolve()
        added = 0
        for raw_item in raw_override.split(","):
            item = raw_item.strip()
            if not item:
                continue
            file_part, sep, node_part = item.partition("::")
            candidate = (resolved_root / file_part).resolve()
            if not candidate.is_relative_to(p1_root) or not candidate.is_file():
                raise BridgeError(
                    f"AIL_P1_PYTEST_TARGET must name existing file(s) under tests/p1: {item!r}",
                    config_category="CONFIG",
                )
            if sep and (not node_part or not _SAFE_PYTEST_NODE_RE.fullmatch(node_part)):
                raise BridgeError(
                    f"AIL_P1_PYTEST_TARGET has invalid node id: {item!r}",
                    config_category="CONFIG",
                )
            rel_file = candidate.relative_to(resolved_root).as_posix()
            targets.append(f"{rel_file}::{node_part}" if sep else rel_file)
            added += 1
        if added == 0:
            raise BridgeError(
                "AIL_P1_PYTEST_TARGET specified no valid targets",
                config_category="CONFIG",
            )
        return targets
    for rel_path in P1_GDN_TEST_FILES:
        if (source_root / rel_path).is_file():
            targets.append(rel_path)
    return targets


def _resolve_megakernel_targets(source_root: Path) -> tuple[list[str], bool, list[str]]:
    pytest_targets = ["tests/probes/test_mk0_mk1.py"]
    if (source_root / MK2_TEST_FILE).is_file():
        pytest_targets.append(MK2_TEST_FILE)
    mk2_runner = source_root / MK2_RUNNER_REL
    has_mk2_runner = mk2_runner.is_file()
    mk2_extra_flags: list[str] = []
    if has_mk2_runner:
        src = mk2_runner.read_text(encoding="utf-8", errors="replace")
        if "--evidence-dir" in src:
            mk2_extra_flags.append("--evidence-dir")
        if "--json-out" in src:
            mk2_extra_flags.append("--json-out")
    return pytest_targets, has_mk2_runner, mk2_extra_flags


def _eval_mk2_report(mk2_json: Path) -> tuple[bool, bool]:
    """Return (ok, explicit_fail) from an optional mk2_report.json."""
    try:
        data = json.loads(mk2_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, False
    if not isinstance(data, dict):
        return False, False
    explicit_fail = False
    ok = True
    if isinstance(data.get("runs"), list):
        runs = [r for r in data["runs"] if isinstance(r, dict)]
        if any(r.get("status") == "FAIL" for r in runs):
            explicit_fail = True
        if not any(r.get("status") == "PASS" for r in runs):
            ok = False
    if isinstance(data.get("passed"), bool):
        if not data["passed"]:
            explicit_fail = True
            ok = False
    if isinstance(data.get("status"), str):
        st = data["status"].upper()
        if st == "FAIL":
            explicit_fail = True
        if st != "PASS":
            ok = False
    return ok, explicit_fail


def _resolve_model_targets(source_root: Path, model_mode: str) -> tuple[list[str], list[str]]:
    if model_mode not in MODEL_MODES:
        raise BridgeError(f"Unsupported --model-mode {model_mode!r}", config_category="CONFIG")
    pytest_targets: list[str] = []
    if model_mode == "regression":
        missing_reg = [
            rel for rel in MODEL_REGRESSION_TEST_FILES if not (source_root / rel).is_file()
        ]
        if missing_reg:
            raise BridgeError(
                f"Model regression missing required test file(s): {', '.join(missing_reg)}",
                config_category="CONFIG",
            )
        pytest_targets.extend(MODEL_REGRESSION_TEST_FILES)
        p2_dir = source_root / "tests" / "p2"
        if p2_dir.is_dir():
            for p in sorted(p2_dir.glob("test_p2_perf_*.py")):
                rel = p.relative_to(source_root).as_posix()
                if rel not in pytest_targets:
                    pytest_targets.append(rel)
        return pytest_targets, []

    runner_modules: list[str] = []
    if model_mode == "smoke":
        has_smoke_runner = (source_root / "experiments" / "p2_perf" / "bench_model_smoke.py").is_file()
        has_full_a5 = (source_root / "tests" / "p2" / "test_qwen3_8_full_a5.py").is_file()
        if not has_smoke_runner and not has_full_a5:
            raise BridgeError(
                "Model smoke requires experiments/p2_perf/bench_model_smoke.py or "
                "tests/p2/test_qwen3_8_full_a5.py",
                config_category="CONFIG",
            )
        if has_smoke_runner:
            runner_modules.append("experiments.p2_perf.bench_model_smoke")
            if (source_root / "tests" / "p2" / "test_p2_perf_r0_cpu.py").is_file():
                pytest_targets.append("tests/p2/test_p2_perf_r0_cpu.py")
            elif has_full_a5:
                pytest_targets.append("tests/p2/test_qwen3_8_full_a5.py")
            else:
                p2_dir = source_root / "tests" / "p2"
                extra_p2 = sorted(p2_dir.glob("test_p2_perf_*.py")) if p2_dir.is_dir() else []
                if extra_p2:
                    pytest_targets.append(extra_p2[0].relative_to(source_root).as_posix())
                else:
                    raise BridgeError(
                        "Model smoke requires tests/p2/test_p2_perf_r0_cpu.py or "
                        "tests/p2/test_qwen3_8_full_a5.py",
                        config_category="CONFIG",
                    )
        else:
            pytest_targets.append("tests/p2/test_qwen3_8_full_a5.py")
        return pytest_targets, runner_modules

    # model_mode == "perf"
    perf_step = (os.environ.get("AIL_MODEL_PERF_STEP") or "all").strip().lower()
    if perf_step not in ("all", "paired", "baseline", "components"):
        raise BridgeError(
            f"AIL_MODEL_PERF_STEP must be one of all/paired/baseline/components, got {perf_step!r}",
            config_category="CONFIG",
        )
    candidates: list[tuple[str, str]] = []
    if perf_step == "paired":
        candidates.append(("experiments/p2_perf/bench_paired.py", "experiments.p2_perf.bench_paired"))
    else:
        if perf_step in ("all", "baseline"):
            candidates.append(("experiments/p2_perf/bench_baseline.py", "experiments.p2_perf.bench_baseline"))
        if perf_step in ("all", "components"):
            candidates.append(("experiments/p2_perf/bench_components.py", "experiments.p2_perf.bench_components"))

    missing_runners = [
        mod_rel for mod_rel, _ in candidates if not (source_root / mod_rel).is_file()
    ]
    if missing_runners:
        raise BridgeError(
            f"Model perf step {perf_step!r} missing required runner script(s): "
            + ", ".join(missing_runners),
            config_category="CONFIG",
        )
    runner_modules = [mod_name for _, mod_name in candidates]
    if not runner_modules:
        raise BridgeError("Model perf resolved zero runner modules", config_category="CONFIG")

    if (source_root / "tests" / "p2" / "test_p2_perf_r0_cpu.py").is_file():
        pytest_targets.append("tests/p2/test_p2_perf_r0_cpu.py")
    elif (source_root / "tests" / "p2" / "test_qwen3_8_full_a5.py").is_file():
        pytest_targets.append("tests/p2/test_qwen3_8_full_a5.py")
    else:
        raise BridgeError(
            "Model perf requires tests/p2/test_p2_perf_r0_cpu.py or "
            "tests/p2/test_qwen3_8_full_a5.py",
            config_category="CONFIG",
        )
    return pytest_targets, runner_modules


def _resolve_serving_targets(source_root: Path) -> list[str]:
    req_file = source_root / SERVING_REQUIRED_TEST_FILE
    if not req_file.is_file():
        raise BridgeError(
            f"Serving gate missing required test file: {SERVING_REQUIRED_TEST_FILE}",
            config_category="CONFIG",
        )
    targets = [SERVING_REQUIRED_TEST_FILE]
    serving_dir = source_root / "tests" / "serving"
    if serving_dir.is_dir():
        for p in sorted(serving_dir.glob("test_*_real_a5.py")):
            rel = p.relative_to(source_root).as_posix()
            if rel not in targets:
                targets.append(rel)
    return targets


def _run_npu_route(
    route: str,
    values: dict[str, str],
    source_root: Path,
    timeout: float,
    *,
    model_mode: str = "smoke",
) -> tuple[int, dict[str, Any]]:
    gdn_pytest_targets: list[str] = []
    mk_pytest_targets: list[str] = []
    model_pytest_targets: list[str] = []
    model_runner_modules: list[str] = []
    serving_pytest_targets: list[str] = []
    has_mk2_runner = False
    mk2_extra_flags: list[str] = []
    if route == "gdn":
        gdn_pytest_targets = _resolve_gdn_pytest_targets(source_root)
    elif route == "megakernel":
        mk_pytest_targets, has_mk2_runner, mk2_extra_flags = _resolve_megakernel_targets(source_root)
    elif route == "model":
        model_pytest_targets, model_runner_modules = _resolve_model_targets(source_root, model_mode)
    elif route == "serving":
        serving_pytest_targets = _resolve_serving_targets(source_root)

    cfg = (
        _validate_model_config(values, source_root)
        if route in ("model", "serving")
        else _validate_device_config(values, source_root)
    )
    ail_python: Path = cfg["python"]
    deps_dir: Path = cfg["deps_dir"]
    ptoas_root: Path = cfg["ptoas_root"]
    cann_setup: Path = cfg["cann_setup"]
    patch_file: Path = cfg["patch_file"]
    ev_dir: Path | None = cfg["evidence_dir"]
    lock_data: dict[str, Any] = cfg["lock"]
    device: str = cfg["device"]
    exclusive: bool = cfg["exclusive"]
    venv_site = _query_venv_site(ail_python)

    commits, commits_ok = _verify_upstream_commits(deps_dir, lock_data)
    simpler_root = deps_dir / "pypto" / "runtime"
    patch_obs = _verify_or_apply_simpler_patch(simpler_root, patch_file, allow_apply=False)
    build_state = _check_simpler_build_state(
        deps_dir,
        lock_data,
        commits["simpler"]["actual"],
        commits["pto_isa"]["actual"],
    )
    if not build_state["ok"]:
        raise BridgeError(
            "Simpler build artifacts missing or stale: " + "; ".join(build_state["reasons"]),
            config_category="DEPENDENCY",
        )

    health_sink: dict[str, Any] = {}
    phase_name = "init"
    win_payload: dict[str, Any] | None = None

    with _run_scratch_dir(ev_dir, route) as (run_dir, persistent):
        stack_check_path = run_dir / "stack_check.py"
        stack_check_path.write_text(_LOADED_STACK_CHECK_SCRIPT, encoding="utf-8")
        stack_out_path = run_dir / "stack_check.json"
        doctor_out_path = run_dir / "doctor.json"
        pytest_log_path = run_dir / f"pytest_{route}.log"
        probe_log_path = run_dir / f"probe_{route}.log"

        bash_lines = _anti_shadowing_exports_bash(
            ail_python=ail_python,
            venv_site=venv_site,
            source_root=source_root,
            deps_dir=deps_dir,
            cann_setup=cann_setup,
            ptoas_root=ptoas_root,
            ptoas_exe=cfg["ptoas_exe"],
            evidence_dir=ev_dir or (run_dir / "ail_evidence"),
            pypto_build_dir=run_dir / "pypto_build",
            run_tmp=run_dir / "tmp",
            device_id=device,
        )
        bash_lines.extend([
            f"export AIL_GATE_STACK_SPEC={shlex.quote(_stack_spec_json(lock_data, deps_dir))}",
            f"{shlex.quote(str(ail_python))} {shlex.quote(str(stack_check_path))} > {shlex.quote(str(stack_out_path))}",
            f"{shlex.quote(str(ail_python))} -m runners.doctor --strict-npu --json > {shlex.quote(str(doctor_out_path))}",
        ])

        cache_opt = f"-o cache_dir={shlex.quote(str(run_dir / 'pytest_cache'))}"
        basetemp_opt = f"--basetemp={shlex.quote(str(run_dir / 'pytest_tmp'))}"
        if route == "device":
            pytest_cmd = (
                f"{shlex.quote(str(ail_python))} -m pytest tests/foundation -m npu -v --color=no "
                f"{cache_opt} {basetemp_opt} 2>&1 | tee {shlex.quote(str(pytest_log_path))}"
            )
            bash_lines.append(pytest_cmd)
        elif route == "e2e":
            pytest_cmd = (
                f"{shlex.quote(str(ail_python))} -m pytest tests/e2e -v --color=no "
                f"{cache_opt} {basetemp_opt} 2>&1 | tee {shlex.quote(str(pytest_log_path))}"
            )
            bash_lines.append(pytest_cmd)
        elif route == "megakernel":
            mk_ev = (ev_dir / "mk") if ev_dir is not None else (run_dir / "ail_evidence" / "mk")
            mk_pytest_cmd = " ".join(shlex.quote(t) for t in mk_pytest_targets)
            bash_lines.append(
                f"{shlex.quote(str(ail_python))} -m pytest {mk_pytest_cmd} -v --color=no "
                f"{cache_opt} {basetemp_opt} > {shlex.quote(str(pytest_log_path))} 2>&1"
            )
            bash_lines.append(
                f"{shlex.quote(str(ail_python))} -m experiments.megakernel.run_mk1 "
                f"--npu --warmup 5 --rounds 20 --evidence-dir {shlex.quote(str(mk_ev))} "
                f"--json-out {shlex.quote(str(run_dir / 'mk1_report.json'))} "
                f"> {shlex.quote(str(probe_log_path))} 2>&1"
            )
            if has_mk2_runner:
                mk2_args = [
                    shlex.quote(str(ail_python)),
                    "-m",
                    "experiments.megakernel.run_mk2",
                    "--npu",
                    "--warmup",
                    "5",
                    "--rounds",
                    "20",
                ]
                if "--evidence-dir" in mk2_extra_flags:
                    mk2_args.extend(["--evidence-dir", shlex.quote(str(mk_ev))])
                if "--json-out" in mk2_extra_flags:
                    mk2_args.extend(["--json-out", shlex.quote(str(run_dir / "mk2_report.json"))])
                bash_lines.append(" ".join(mk2_args) + f" >> {shlex.quote(str(probe_log_path))} 2>&1")
        elif route == "gdn":
            gdn_ev = ev_dir if ev_dir is not None else (run_dir / "ail_evidence")
            gdn_pytest_cmd = " ".join(shlex.quote(t) for t in gdn_pytest_targets)
            bash_lines.append(
                f"{shlex.quote(str(ail_python))} -m pytest {gdn_pytest_cmd} -v --color=no "
                f"{cache_opt} {basetemp_opt} > {shlex.quote(str(pytest_log_path))} 2>&1"
            )
            bash_lines.append(
                f"{shlex.quote(str(ail_python))} -m experiments.gdn.run_gdn "
                f"--mode npu --with-conv --record-a5-gaps --evidence-dir {shlex.quote(str(gdn_ev))} "
                f"> {shlex.quote(str(probe_log_path))} 2>&1"
            )
        elif route == "model":
            model_ev = (ev_dir / "p2_perf") if ev_dir is not None else (run_dir / "ail_evidence" / "p2_perf")
            model_pytest_cmd = " ".join(shlex.quote(t) for t in model_pytest_targets)
            if model_mode == "smoke" and model_pytest_targets == ["tests/p2/test_qwen3_8_full_a5.py"]:
                k_filter = "-k test_npu_qwen3_8_64l_prefill_t17_and_t130_plus_32_decode_logits_parity"
                bash_lines.append(
                    f"{shlex.quote(str(ail_python))} -m pytest {model_pytest_cmd} {k_filter} -v --color=no "
                    f"{cache_opt} {basetemp_opt} > {shlex.quote(str(pytest_log_path))} 2>&1"
                )
            else:
                bash_lines.append(
                    f"{shlex.quote(str(ail_python))} -m pytest {model_pytest_cmd} -v --color=no "
                    f"{cache_opt} {basetemp_opt} > {shlex.quote(str(pytest_log_path))} 2>&1"
                )
            for mod_name in model_runner_modules:
                short_name = mod_name.rsplit(".", 1)[-1]
                json_out = run_dir / f"{short_name}_{model_mode}_report.json"
                if short_name == "bench_baseline":
                    extra_mode = f" --mode {shlex.quote(model_mode)}"
                elif short_name == "bench_paired":
                    extra_mode = " --mode paired"
                else:
                    extra_mode = ""
                bash_lines.append(
                    f"{shlex.quote(str(ail_python))} -m {mod_name}{extra_mode} "
                    f"--evidence-dir {shlex.quote(str(model_ev))} "
                    f"--json-out {shlex.quote(str(json_out))} "
                    f">> {shlex.quote(str(probe_log_path))} 2>&1"
                )
        elif route == "serving":
            serving_pytest_cmd = " ".join(shlex.quote(t) for t in serving_pytest_targets)
            bash_lines.append(
                f"{shlex.quote(str(ail_python))} -m pytest {serving_pytest_cmd} -v -s --color=no "
                f"{cache_opt} {basetemp_opt} > {shlex.quote(str(pytest_log_path))} 2>&1"
            )
        else:
            raise AssertionError(f"unsupported NPU route: {route}")

        command_script = "\n".join(bash_lines)

        try:
            with device_runtime.open_device_window(
                device,
                exclusive=exclusive,
                exclusive_env_name="AIL_NPU_REQUIRE_EXCLUSIVE_DEVICE",
            ) as finalize_window:
                phase_name = route
                try:
                    completed = device_runtime.run_host_bash_monitored(
                        command_script,
                        mode=route,
                        device=device,
                        monitor_sink=health_sink,
                        phase_getter=lambda: phase_name,
                        occupancy_policy="exclusive",
                        abort_on_external_occupancy=exclusive,
                        cwd=source_root,
                        env=_clean_base_env(),
                        timeout=timeout,
                    )
                finally:
                    _, win_payload = finalize_window()
        except device_runtime.DeviceRuntimeError as exc:
            completed = getattr(exc, "completed", None)
            completed_rc = getattr(exc, "completed_returncode", None)
            pytest_text = (
                pytest_log_path.read_text(encoding="utf-8", errors="replace")
                if pytest_log_path.is_file()
                else (getattr(completed, "stdout", "") or "")
            )
            counts = _parse_pytest_counts(pytest_text)
            probe_text = (
                probe_log_path.read_text(encoding="utf-8", errors="replace")
                if probe_log_path.is_file()
                else ""
            )
            mk_failed = False
            if route == "megakernel":
                mk_json = run_dir / "mk1_report.json"
                if mk_json.is_file():
                    try:
                        mk_data = json.loads(mk_json.read_text(encoding="utf-8"))
                        runs = mk_data.get("runs", [])
                        mk_failed = bool(runs) and any(
                            r.get("status") == "FAIL" for r in runs if isinstance(r, dict)
                        )
                    except json.JSONDecodeError:
                        mk_failed = False
                if has_mk2_runner:
                    mk_ev_dir = (ev_dir / "mk") if ev_dir is not None else (run_dir / "ail_evidence" / "mk")
                    for cand in (run_dir / "mk2_report.json", mk_ev_dir / "mk2_report.json"):
                        if cand.is_file():
                            _, mk2_exp_fail = _eval_mk2_report(cand)
                            if mk2_exp_fail:
                                mk_failed = True
            gdn_failed = route == "gdn" and "passed=False" in probe_text
            combined_out = (
                pytest_text
                + "\n"
                + probe_text
                + "\n"
                + (getattr(completed, "stderr", "") or "")
            ).lower()
            non_blocked_nonzero = (
                completed_rc is not None
                and completed_rc > 0
                and completed_rc != adapter_runtime.BLOCKED_ENV
            )
            explicit_numeric_text = non_blocked_nonzero and any(
                tok in combined_out
                for tok in ("numerical", "allclose", "mismatch", "assertionerror", "failed")
            )
            if counts["testsFailed"] > 0 or mk_failed or gdn_failed or explicit_numeric_text:
                obs_fail: dict[str, Any] = {
                    "route": route,
                    "exitCodeZero": False,
                    "numericalFailurePreserved": True,
                    "numericalOk": False,
                    "error": str(exc),
                    "errorCategory": "numerical",
                    "failoverCause": "numerical_failure_preserved",
                    "healthMonitoring": health_sink,
                    **counts,
                }
                if exc.occupancy is not None:
                    obs_fail["deviceOccupancy"] = exc.occupancy
                if win_payload is not None:
                    obs_fail["deviceWindow"] = win_payload
                    obs_fail.update(device_runtime.window_evidence(win_payload["occupancy"], win_payload))
                print(
                    f"{PROG}: explicit numerical/test failure preserved despite health/cleanup error: {exc}",
                    file=sys.stderr,
                )
                return 1, obs_fail

            cause = _classify_device_runtime_cause(exc, health_sink)
            obs_err: dict[str, Any] = {
                "route": route,
                "exitCodeZero": False,
                "error": str(exc),
                "errorCategory": exc.category,
                "healthMonitoring": health_sink,
            }
            if cause:
                obs_err["failoverCause"] = cause
            if exc.occupancy is not None:
                obs_err["deviceOccupancy"] = exc.occupancy
            if win_payload is not None:
                obs_err["deviceWindow"] = win_payload
                obs_err.update(device_runtime.window_evidence(win_payload["occupancy"], win_payload))
            print(f"{PROG}: {exc}", file=sys.stderr)
            return adapter_runtime.BLOCKED_ENV, obs_err
        except subprocess.TimeoutExpired as exc:
            obs_to: dict[str, Any] = {
                "route": route,
                "exitCodeZero": False,
                "error": f"{route} timed out after {timeout}s: {exc}",
                "errorCategory": "timeout",
                "healthMonitoring": health_sink,
            }
            if win_payload is not None:
                obs_to["deviceWindow"] = win_payload
                obs_to.update(device_runtime.window_evidence(win_payload["occupancy"], win_payload))
            print(f"{PROG}: {obs_to['error']}", file=sys.stderr)
            return 1, obs_to

        loaded_runtime: dict[str, Any] = {}
        if stack_out_path.is_file():
            try:
                loaded_runtime = json.loads(stack_out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded_runtime = {}

        doctor_report: dict[str, Any] = {}
        if doctor_out_path.is_file():
            try:
                doctor_report = json.loads(doctor_out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                doctor_report = {}

        pytest_text = pytest_log_path.read_text(encoding="utf-8", errors="replace") if pytest_log_path.is_file() else (completed.stdout or "")
        counts = _parse_pytest_counts(pytest_text)
        probe_text = probe_log_path.read_text(encoding="utf-8", errors="replace") if probe_log_path.is_file() else ""

        doctor_ok = (
            doctor_report.get("overall_status") == "PASS"
            and doctor_report.get("mode") == "strict_npu"
        )
        loaded_ok = bool(loaded_runtime.get("loadedRuntimeVerified"))
        no_shadow = bool(loaded_runtime.get("noCannShadowing"))
        probe_ok = True
        if route == "megakernel":
            mk_json = run_dir / "mk1_report.json"
            if mk_json.is_file():
                try:
                    mk_data = json.loads(mk_json.read_text(encoding="utf-8"))
                    probe_ok = any(r.get("status") == "PASS" for r in mk_data.get("runs", []))
                except json.JSONDecodeError:
                    probe_ok = False
            else:
                probe_ok = False
            if probe_ok and has_mk2_runner:
                if completed.returncode != 0 or "passed=False" in probe_text:
                    probe_ok = False
                else:
                    mk_ev_dir = (ev_dir / "mk") if ev_dir is not None else (run_dir / "ail_evidence" / "mk")
                    for cand in (run_dir / "mk2_report.json", mk_ev_dir / "mk2_report.json"):
                        if cand.is_file():
                            mk2_ok, _ = _eval_mk2_report(cand)
                            if not mk2_ok:
                                probe_ok = False
                                break
        elif route == "gdn":
            probe_ok = completed.returncode == 0 and "passed=True" in probe_text
        elif route == "model":
            probe_ok = completed.returncode == 0
            if model_mode == "perf" and not model_runner_modules:
                probe_ok = False
            for mod_name in model_runner_modules:
                short_name = mod_name.rsplit(".", 1)[-1]
                json_out = run_dir / f"{short_name}_{model_mode}_report.json"
                if not json_out.is_file():
                    probe_ok = False
                    break
                try:
                    rep = json.loads(json_out.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    probe_ok = False
                    break
                if (
                    not isinstance(rep, dict)
                    or rep.get("passed") is not True
                    or rep.get("status") != "PASS"
                ):
                    probe_ok = False
                    break

        elif route == "serving":
            probe_ok = completed.returncode == 0

        skip_ok = (
            (counts["testsSkipped"] == 0)
            if (route == "serving" or (route == "model" and model_mode in ("smoke", "regression", "perf")))
            else True
        )
        all_ok = (
            completed.returncode == 0
            and doctor_ok
            and loaded_ok
            and no_shadow
            and commits_ok
            and bool(patch_obs["verified"])
            and counts["testsFailed"] == 0
            and counts["testsCollected"] > 0
            and skip_ok
            and probe_ok
        )

        assert win_payload is not None
        obs: dict[str, Any] = {
            "route": route,
            "exitCodeZero": all_ok,
            "deviceId": device,
            "upstreamLockVerified": commits_ok,
            "simplerPatchVerified": bool(patch_obs["verified"]),
            "doctorStrictPassed": doctor_ok,
            "loadedRuntimeVerified": loaded_ok,
            "noCannShadowing": no_shadow,
            "loadedRuntime": loaded_runtime,
            "upstreamCommits": commits,
            **counts,
            "testsCollectedPositive": counts["testsCollected"] > 0,
            "notAllSkipped": 0 <= counts["testsSkipped"] < counts["testsCollected"],
            "healthMonitoring": health_sink,
            **device_runtime.window_evidence(win_payload["occupancy"], win_payload),
            "logFiles": {
                "runDir": str(run_dir) if persistent else None,
                "doctorJson": str(doctor_out_path) if persistent else None,
                "pytestLog": str(pytest_log_path) if persistent else None,
                "probeLog": str(probe_log_path) if persistent and probe_log_path.is_file() else None,
            },
        }
        if route in {"megakernel", "gdn"}:
            obs["probePassed"] = probe_ok
            obs["pytestTargets"] = gdn_pytest_targets if route == "gdn" else mk_pytest_targets
            if route == "megakernel":
                obs["mk2RunnerDetected"] = has_mk2_runner
            if probe_text:
                obs["probeSummary"] = "\n".join(probe_text.splitlines()[-25:])
        elif route == "model":
            obs["modelMode"] = model_mode
            obs["weightsDir"] = str(cfg["weights_dir"])
            obs["pytestTargets"] = model_pytest_targets
            obs["modelRunners"] = model_runner_modules
            obs["probePassed"] = probe_ok
            if probe_text:
                obs["probeSummary"] = "\n".join(probe_text.splitlines()[-25:])
        elif route == "serving":
            obs["weightsDir"] = str(cfg["weights_dir"])
            obs["pytestTargets"] = serving_pytest_targets
        if not all_ok:
            tail = "\n".join((completed.stderr or pytest_text).splitlines()[-20:])
            print(f"{PROG}: {route} failed (rc={completed.returncode}, doctor_ok={doctor_ok}, probe_ok={probe_ok})\n{tail}", file=sys.stderr)
        return (0 if all_ok else 1), obs


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=PROG, description="Host-local ail-npu gate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-config", action="store_true")
    mode.add_argument("--check-config-build", action="store_true")
    mode.add_argument("--check-config-device", action="store_true")
    mode.add_argument("--check-config-model", action="store_true")
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--device", action="store_true")
    mode.add_argument("--e2e", action="store_true")
    mode.add_argument("--megakernel", action="store_true")
    mode.add_argument("--gdn", action="store_true")
    mode.add_argument("--model", action="store_true")
    mode.add_argument("--serving", action="store_true")
    parser.add_argument("--model-mode", choices=MODEL_MODES, default="smoke")
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    source_root = _source_root()
    is_check = (
        args.check_config
        or args.check_config_build
        or args.check_config_device
        or args.check_config_model
    )

    try:
        values = machine_values()
        if args.check_config:
            _validate_base_config(values, source_root)
            return 0
        if args.check_config_build:
            _validate_build_config(values, source_root, allow_missing_ptoas_if_venv=True)
            return 0
        if args.check_config_device:
            _validate_device_config(values, source_root)
            return 0
        if args.check_config_model:
            _validate_model_config(values, source_root)
            return 0

        if args.cpu:
            rc, obs = _run_cpu_route(values, source_root, args.timeout)
        elif args.build:
            rc, obs = _run_build_route(values, source_root, args.timeout)
        elif args.device:
            rc, obs = _run_npu_route("device", values, source_root, args.timeout)
        elif args.e2e:
            rc, obs = _run_npu_route("e2e", values, source_root, args.timeout)
        elif args.megakernel:
            rc, obs = _run_npu_route("megakernel", values, source_root, args.timeout)
        elif args.gdn:
            rc, obs = _run_npu_route("gdn", values, source_root, args.timeout)
        elif args.model:
            rc, obs = _run_npu_route("model", values, source_root, args.timeout, model_mode=args.model_mode)
        elif args.serving:
            rc, obs = _run_npu_route("serving", values, source_root, args.timeout)
        else:
            raise AssertionError("unreachable")
        _emit_json(obs)
        return rc
    except BridgeError as exc:
        if is_check:
            _emit_config_observation(exc.config_category, str(exc))
        else:
            err_obs: dict[str, Any] = {
                "exitCodeZero": False,
                "error": str(exc),
                "errorCategory": exc.error_category,
            }
            if exc.failover_cause:
                err_obs["failoverCause"] = exc.failover_cause
            if exc.device_occupancy is not None:
                err_obs["deviceOccupancy"] = exc.device_occupancy
            _emit_json(err_obs)
        _die(exc.EXIT, str(exc))
    except device_runtime.DeviceRuntimeError as exc:
        if is_check:
            _emit_config_observation("DEVICE", str(exc))
        else:
            cause = _classify_device_runtime_cause(exc)
            err_obs = {
                "exitCodeZero": False,
                "error": str(exc),
                "errorCategory": exc.category,
            }
            if cause:
                err_obs["failoverCause"] = cause
            if exc.occupancy is not None:
                err_obs["deviceOccupancy"] = exc.occupancy
            _emit_json(err_obs)
        _die(exc.EXIT, str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
