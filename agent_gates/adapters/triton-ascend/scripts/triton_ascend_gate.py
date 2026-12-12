#!/usr/bin/env python3
"""Host-local triton-ascend build, CPU/IR, and NPU device gates.

Scope
-----

This Adapter serves the ``triton-ascend`` profile for ``triton-ascend``:

* ``--build`` (``triton-ascend-build``): incrementally stages ``--source`` into
  ``TRITON_ASCEND_WORK_ROOT/stage`` (keeping ``--source`` strictly read-only,
  ``sourceWrite: false``), compiles ``triton_ascend`` with ``<= 16`` parallel
  jobs against ``TRITON_ASCEND_LLVM_SYSPATH`` and ``TRITON_ASCEND_ASCENDNPU_IR_SRC``
  (or the initialized submodule), installs the built wheel into an isolated
  ``TRITON_ASCEND_WORK_ROOT/site-packages`` directory without touching the host
  Conda environment's installed packages, and probes ``libtriton.so``,
  ``triton-opt``, ``triton.language.extra.tla``, and ``tla_builder``.
* ``--cpu`` (``triton-ascend-cpu``): runs Host/CPU ``pytest`` suites (defaulting
  to offline TLA IR tests with ``TLA_TEST_STAGE=ir``) with
  ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` and ``PYTHONPATH`` pointing to the
  isolated build, and emits JUnit XML counts.
* ``--device`` (``triton-ascend-device``): opens an ``npu:<id>``
  ``deviceWindow`` advisory lock, probes card occupancy via ``npu-smi``,
  sources CANN and activates Conda with ``PYTHONPATH`` pointing to the
  isolated build, verifies real NPU allocation, FP32/BF16 ops, synchronization,
  and ``tla`` readiness, and optionally executes configured device tests
  inside the window.

Output contract
---------------

Standard output carries exactly one JSON object and nothing else. Diagnostics
go to stderr. Exit code 75 maps to ``BLOCKED_ENV``.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import fcntl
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
import time
import xml.etree.ElementTree as ET

PROG = 'triton-ascend-gate'
ADAPTER_DIR = Path(__file__).resolve().parent.parent

MAX_NINJA_JOBS = 16
DEFAULT_NINJA_JOBS = '16'
MAX_LINK_JOBS = 4
DEFAULT_LINK_JOBS = '2'
DEFAULT_TIMEOUT = 3300.0
DEFAULT_CPU_TIMEOUT = 600.0
DEFAULT_DEVICE_TIMEOUT = 1200.0
DEFAULT_WINDOW_WAIT_SECONDS = 60.0
SMI_TRANSIENT_RETRY_CODES = frozenset({215})
SMI_RETRY_BACKOFF_SECONDS = (0.15, 0.35)

# Kept in strict parity with agent_gates.machine_env.TRITON_ASCEND_KEYS.
TRITON_ASCEND_KEYS = (
    'TRITON_ASCEND_CANN_SETUP',
    'TRITON_ASCEND_CONDA_SH',
    'TRITON_ASCEND_CONDA_ENV',
    'TRITON_ASCEND_CONDA_ENVS_PATH',
    'TRITON_ASCEND_PYTHON',
    'TRITON_ASCEND_LLVM_SYSPATH',
    'TRITON_ASCEND_ASCENDNPU_IR_SRC',
    'TRITON_ASCEND_BISHENGIR_BIN',
    'TRITON_ASCEND_WORK_ROOT',
    'TRITON_ASCEND_CMAKE_BIN',
    'TRITON_ASCEND_BUILD_SUBDIR',
    'TRITON_ASCEND_NINJA_JOBS',
    'TRITON_ASCEND_LINK_JOBS',
    'TRITON_ASCEND_BUILD_UT',
    'TRITON_ASCEND_CPU_TESTS',
    'TRITON_ASCEND_DEVICE_TESTS',
    'TRITON_ASCEND_DEVICE_TEST_MODE',
)
TOOLCHAIN_KEYS = TRITON_ASCEND_KEYS
ALLOWED = frozenset(TRITON_ASCEND_KEYS)

REQUIRED = (
    'TRITON_ASCEND_CANN_SETUP',
    'TRITON_ASCEND_CONDA_SH',
    'TRITON_ASCEND_CONDA_ENV',
)

NOT_MACHINE_KEYS = frozenset({
    'TRITON_ASCEND_ENV_FILE',
    'TRITON_ASCEND_DEVICE_ID',
    'TRITON_ASCEND_REQUIRE_EXCLUSIVE_DEVICE',
    'TRITON_ASCEND_SMI',
})

DEFAULT_CPU_TESTS = (
    'third_party/ascend/unittest/tla_ut/test_jit.py',
    'third_party/ascend/unittest/tla_ut/test_range.py',
)

SAFE_BUILD_SUBDIR = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_ASSIGN = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
_PROC_MEM_LINE = re.compile(
    r'Process id\s*:\s*(\d+)\s+Process name\s*:\s*(.*?)\s+Process memory\(MB\)\s*:\s*(\d+)'
)
GIT_SAFE = (
    '-c', 'core.fsmonitor=false',
    '-c', 'core.hooksPath=/dev/null',
    '-c', 'core.pager=cat',
    '-c', 'core.untrackedCache=false',
)


class BridgeError(ValueError):
    """A machine file or environment fault; mapped to BLOCKED_ENV (exit 75)."""


class DeviceWindowBusy(BridgeError):
    """Raised when the device window lease cannot be acquired in time."""


def _die(code: int, message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_env_file(text: str, path: Path) -> dict[str, str]:
    """Parse strict NAME=VALUE data without executing or expanding shell code."""
    values: dict[str, str] = {}
    for number, raw in enumerate(str(text).splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        match = _ASSIGN.match(line)
        if match is None:
            raise BridgeError(f'{path}: line {number} is not a NAME=value assignment: {raw!r}')
        key, value = match.group(1), match.group(2).strip()
        if key in NOT_MACHINE_KEYS:
            raise BridgeError(
                f'{path}: line {number} sets {key}, which is a launch value, '
                f'not machine configuration; pass it on the command line or environment instead'
            )
        if key not in ALLOWED:
            raise BridgeError(
                f'{path}: line {number} sets unknown key {key!r}; '
                f'allowed keys are {", ".join(sorted(ALLOWED))}'
            )
        if key in values:
            raise BridgeError(f'{path}: line {number} sets {key} a second time')
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        elif value[:1] in ('"', "'") or value[-1:] in ('"', "'"):
            raise BridgeError(f'{path}: line {number} has an unbalanced quote in {raw!r}')
        values[key] = value
    return values


def default_env_file() -> Path | None:
    """Return sibling env.sh beside this adapter if present."""
    candidate = ADAPTER_DIR / 'env.sh'
    return candidate if candidate.is_file() else None


def resolved_env_file() -> Path | None:
    """Resolve explicit TRITON_ASCEND_ENV_FILE or sibling env.sh."""
    explicit = (os.environ.get('TRITON_ASCEND_ENV_FILE') or '').strip()
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            raise BridgeError(f'TRITON_ASCEND_ENV_FILE must be an absolute path: {explicit!r}')
        if path.is_symlink() or not path.is_file():
            raise BridgeError(f'TRITON_ASCEND_ENV_FILE is not a regular non-symlink file: {explicit!r}')
        return path
    return default_env_file()


def machine_values() -> dict[str, str]:
    """Read machine configuration strictly from env.sh and reject shell conflicts."""
    path = resolved_env_file()
    if path is None:
        raise BridgeError(
            f'no machine file: set TRITON_ASCEND_ENV_FILE or create {ADAPTER_DIR / "env.sh"}'
        )
    try:
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        raise BridgeError(f'cannot read {path}: {exc}') from exc
    values = _parse_env_file(text, path)

    for name in sorted(os.environ):
        if not name.startswith('TRITON_ASCEND_') or name in NOT_MACHINE_KEYS:
            continue
        exported = (os.environ.get(name) or '').strip()
        if not exported:
            continue
        if name not in ALLOWED:
            raise BridgeError(
                f'{name} is exported in the environment but is not a machine-file key'
            )
        if name not in values or not values[name].strip():
            raise BridgeError(
                f'{name} is exported as {exported!r}, but machine values are read only from {path}'
            )
        if exported != values[name].strip():
            raise BridgeError(
                f'{name} is {exported!r} in the launching environment but {values[name]!r} in '
                f'{path}; machine values are read from that file only'
            )
    return values


def _required(values: dict[str, str], name: str) -> str:
    value = (values.get(name) or '').strip()
    if not value:
        raise BridgeError(f'{name} is required in the machine file')
    return value


def _abs_path(raw: str, name: str) -> Path:
    path = Path(os.path.expanduser(raw))
    if not path.is_absolute():
        raise BridgeError(f'{name} must be an absolute path: {raw!r}')
    if '\n' in raw or '\r' in raw or '\x00' in raw:
        raise BridgeError(f'{name} contains invalid control characters')
    return path


def _required_file(values: dict[str, str], name: str) -> Path:
    path = _abs_path(_required(values, name), name)
    if not path.is_file():
        raise BridgeError(f'{name} does not name an existing file: {path}')
    return path


def _required_dir(values: dict[str, str], name: str) -> Path:
    path = _abs_path(_required(values, name), name)
    if not path.is_dir():
        raise BridgeError(f'{name} does not name an existing directory: {path}')
    return path


def build_subdir(values: dict[str, str]) -> str:
    """Validate single-level build subdirectory name matching machine_env."""
    if 'TRITON_ASCEND_BUILD_SUBDIR' in values:
        raw = values['TRITON_ASCEND_BUILD_SUBDIR']
        if not raw.strip():
            raise BridgeError('TRITON_ASCEND_BUILD_SUBDIR is set but empty')
        raw = raw.strip()
        if not SAFE_BUILD_SUBDIR.fullmatch(raw) or raw in {'.', '..'}:
            raise BridgeError(
                f'TRITON_ASCEND_BUILD_SUBDIR must be a plain directory name: {raw!r}'
            )
        return raw
    return 'build'


def ninja_jobs(values: dict[str, str]) -> str:
    """Validate build job count, strictly enforcing the <= 16-core limit."""
    if 'TRITON_ASCEND_NINJA_JOBS' in values:
        raw = values['TRITON_ASCEND_NINJA_JOBS']
        if not raw.strip():
            raise BridgeError('TRITON_ASCEND_NINJA_JOBS is set but empty')
        raw = raw.strip()
        if not raw.isdigit() or int(raw) < 1:
            raise BridgeError(f'TRITON_ASCEND_NINJA_JOBS must be a positive integer: {raw!r}')
        jobs = int(raw)
        if jobs > MAX_NINJA_JOBS:
            raise BridgeError(
                f'TRITON_ASCEND_NINJA_JOBS={jobs} exceeds the maximum allowed {MAX_NINJA_JOBS} cores'
            )
        return str(jobs)
    return DEFAULT_NINJA_JOBS


def link_jobs(values: dict[str, str]) -> str:
    """Validate TRITON_PARALLEL_LINK_JOBS (1..4)."""
    raw = (values.get('TRITON_ASCEND_LINK_JOBS') or '').strip()
    if not raw:
        return DEFAULT_LINK_JOBS
    if not raw.isdigit() or not (1 <= int(raw) <= MAX_LINK_JOBS):
        raise BridgeError(
            f'TRITON_ASCEND_LINK_JOBS must be an integer in 1..{MAX_LINK_JOBS}: {raw!r}'
        )
    return str(int(raw))


def on_off_flag(values: dict[str, str], key: str, default: str = 'OFF') -> str:
    """Validate an optional ON/OFF build flag."""
    raw = (values.get(key) or '').strip()
    if not raw:
        return default
    upper = raw.upper()
    if upper not in {'ON', 'OFF'}:
        raise BridgeError(f'{key} must be ON or OFF: {raw!r}')
    return upper


def device_test_mode(values: dict[str, str]) -> str:
    """Validate TRITON_ASCEND_DEVICE_TEST_MODE."""
    raw = (values.get('TRITON_ASCEND_DEVICE_TEST_MODE') or '').strip().lower()
    if not raw:
        return 'auto'
    if raw not in {'auto', 'script', 'pytest'}:
        raise BridgeError(
            f'TRITON_ASCEND_DEVICE_TEST_MODE must be auto, script, or pytest: {raw!r}'
        )
    return raw


def _python_executable(values: dict[str, str]) -> Path:
    """Resolve the python3 binary inside the configured Conda environment."""
    explicit = (values.get('TRITON_ASCEND_PYTHON') or '').strip()
    if explicit:
        path = _abs_path(explicit, 'TRITON_ASCEND_PYTHON')
        if not path.is_file() or not os.access(path, os.X_OK):
            raise BridgeError(f'TRITON_ASCEND_PYTHON is not an executable file: {path}')
        return path

    conda_sh = _required_file(values, 'TRITON_ASCEND_CONDA_SH')
    conda_env = _required(values, 'TRITON_ASCEND_CONDA_ENV')
    env_as_path = Path(conda_env)
    if env_as_path.is_absolute():
        candidate = env_as_path / 'bin' / 'python3'
    else:
        envs_root = (values.get('TRITON_ASCEND_CONDA_ENVS_PATH') or '').strip()
        if envs_root:
            base = _abs_path(envs_root, 'TRITON_ASCEND_CONDA_ENVS_PATH')
            candidate = base / conda_env / 'bin' / 'python3'
        else:
            conda_base = conda_sh.resolve().parents[2]
            candidate = conda_base / 'envs' / conda_env / 'bin' / 'python3'
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise BridgeError(
            f'cannot locate executable python3 for conda env {conda_env!r}: {candidate}'
        )
    return candidate


def _conda_envs_path(values: dict[str, str]) -> str | None:
    raw = (values.get('TRITON_ASCEND_CONDA_ENVS_PATH') or '').strip()
    if not raw:
        return None
    return str(_abs_path(raw, 'TRITON_ASCEND_CONDA_ENVS_PATH'))


def _validate_work_root(values: dict[str, str], source: Path) -> Path:
    raw = _required(values, 'TRITON_ASCEND_WORK_ROOT')
    path = _abs_path(raw, 'TRITON_ASCEND_WORK_ROOT')
    if path.is_symlink():
        raise BridgeError(f'TRITON_ASCEND_WORK_ROOT must not be a symlink: {path}')
    src_resolved = source.resolve()
    work_resolved = path.resolve(strict=False)
    if work_resolved == src_resolved or work_resolved.is_relative_to(src_resolved):
        raise BridgeError(
            f'TRITON_ASCEND_WORK_ROOT must be outside --source ({src_resolved}): {work_resolved}'
        )
    if src_resolved.is_relative_to(work_resolved):
        raise BridgeError(
            f'--source must not live inside TRITON_ASCEND_WORK_ROOT: {work_resolved}'
        )
    return path


def _isolated_site_packages(work_root: Path) -> Path:
    return work_root / 'site-packages'


def _resolve_ascendnpu_ir_src(values: dict[str, str], source: Path) -> Path:
    raw = (values.get('TRITON_ASCEND_ASCENDNPU_IR_SRC') or '').strip()
    if raw:
        path = _abs_path(raw, 'TRITON_ASCEND_ASCENDNPU_IR_SRC')
        if not path.is_dir():
            raise BridgeError(f'TRITON_ASCEND_ASCENDNPU_IR_SRC is not a directory: {path}')
        if not (path / 'CMakeLists.txt').is_file():
            raise BridgeError(
                f'TRITON_ASCEND_ASCENDNPU_IR_SRC missing CMakeLists.txt: {path}'
            )
        return path
    submodule = source / 'third_party' / 'ascend' / 'AscendNPU-IR'
    if not (submodule / 'CMakeLists.txt').is_file():
        raise BridgeError(
            f'AscendNPU-IR source not found: initialize {submodule} or set TRITON_ASCEND_ASCENDNPU_IR_SRC'
        )
    return submodule


def _relative_test_paths(
    values: dict[str, str],
    key: str,
    source: Path,
    *,
    defaults: tuple[str, ...] = (),
    require_exists: bool = True,
) -> list[str]:
    raw = (values.get(key) or '').strip()
    if not raw:
        items = list(defaults)
    else:
        items = [part.strip() for part in re.split(r'[,\s]+', raw) if part.strip()]
        if not items:
            raise BridgeError(f'{key} names no test path')
    src_resolved = source.resolve()
    validated: list[str] = []
    for item in items:
        rel = Path(item)
        if rel.is_absolute() or '..' in rel.parts:
            raise BridgeError(f'{key} test path must be relative inside source root: {item!r}')
        target = (src_resolved / rel).resolve()
        if not target.is_relative_to(src_resolved):
            raise BridgeError(f'{key} test path escapes source root: {item!r}')
        if require_exists and not target.exists():
            raise BridgeError(f'{key} test path does not exist: {item}')
        validated.append(rel.as_posix())
    return validated


def _find_tool(name: str, extra_dirs: list[Path] | None = None) -> str | None:
    search_parts = [str(d) for d in (extra_dirs or []) if d]
    existing = os.environ.get('PATH', '')
    if existing:
        search_parts.append(existing)
    return shutil.which(name, path=os.pathsep.join(search_parts))


def _check_common(values: dict[str, str], source: Path) -> Path:
    for name in REQUIRED:
        _required(values, name)
    _required_file(values, 'TRITON_ASCEND_CANN_SETUP')
    _required_file(values, 'TRITON_ASCEND_CONDA_SH')
    _conda_envs_path(values)
    py = _python_executable(values)
    _validate_work_root(values, source)
    build_subdir(values)
    ninja_jobs(values)
    link_jobs(values)
    on_off_flag(values, 'TRITON_ASCEND_BUILD_UT', 'OFF')
    device_test_mode(values)
    bisheng_bin = (values.get('TRITON_ASCEND_BISHENGIR_BIN') or '').strip()
    if bisheng_bin:
        bdir = _abs_path(bisheng_bin, 'TRITON_ASCEND_BISHENGIR_BIN')
        if not bdir.is_dir():
            raise BridgeError(f'TRITON_ASCEND_BISHENGIR_BIN is not a directory: {bdir}')
    if not (source / 'third_party' / 'ascend' / 'CMakeLists.txt').is_file():
        raise BridgeError(
            f'{source} does not look like triton-ascend (missing third_party/ascend/CMakeLists.txt)'
        )
    return py


def check_config_build(values: dict[str, str], source: Path) -> int:
    """Validate build toolchain, LLVM, AscendNPU-IR, and concurrency cap without compiling."""
    py = _check_common(values, source)
    if not (source / 'CMakeLists.txt').is_file() or not (source / 'setup.py').is_file():
        raise BridgeError(f'{source} is missing CMakeLists.txt or setup.py')
    llvm_dir = _required_dir(values, 'TRITON_ASCEND_LLVM_SYSPATH')
    for sub in ('include', 'lib'):
        if not (llvm_dir / sub).is_dir():
            raise BridgeError(f'TRITON_ASCEND_LLVM_SYSPATH missing {sub}/ directory: {llvm_dir}')
    if not (llvm_dir / 'bin' / 'FileCheck').is_file():
        raise BridgeError(f'TRITON_ASCEND_LLVM_SYSPATH missing bin/FileCheck: {llvm_dir}')
    _resolve_ascendnpu_ir_src(values, source)

    cmake_cfg = (values.get('TRITON_ASCEND_CMAKE_BIN') or '').strip()
    if cmake_cfg:
        cmake_path = _abs_path(cmake_cfg, 'TRITON_ASCEND_CMAKE_BIN')
        if not cmake_path.is_file() or not os.access(cmake_path, os.X_OK):
            raise BridgeError(f'TRITON_ASCEND_CMAKE_BIN is not executable: {cmake_path}')

    conda_bin = py.parent
    for tool in ('clang', 'clang++', 'ninja'):
        if _find_tool(tool, [conda_bin]) is None:
            raise BridgeError(f'required build tool not found on PATH: {tool}')
    if _find_tool('ld.lld', [conda_bin]) is None and _find_tool('lld', [conda_bin]) is None:
        raise BridgeError('required linker ld.lld or lld not found on PATH')
    print(f'{PROG}: build configuration ok (jobs<={ninja_jobs(values)})', file=sys.stderr)
    return 0


def check_config_cpu(values: dict[str, str], source: Path) -> int:
    """Validate Host/CPU test configuration without sourcing CANN or running pytest."""
    _check_common(values, source)
    tests = _relative_test_paths(
        values, 'TRITON_ASCEND_CPU_TESTS', source, defaults=DEFAULT_CPU_TESTS, require_exists=True
    )
    if not tests:
        raise BridgeError('no CPU test paths resolved')
    print(f'{PROG}: cpu configuration ok ({len(tests)} target(s))', file=sys.stderr)
    return 0


def check_config_device(values: dict[str, str], source: Path) -> int:
    """Validate NPU device gate configuration without acquiring hardware."""
    _check_common(values, source)
    _relative_test_paths(
        values, 'TRITON_ASCEND_DEVICE_TESTS', source, defaults=(), require_exists=True
    )
    dev = device_id()
    if dev is not None and not dev.isdigit():
        raise BridgeError(f'TRITON_ASCEND_DEVICE_ID must be a nonnegative integer: {dev!r}')
    print(f'{PROG}: device configuration ok', file=sys.stderr)
    return 0


def device_id() -> str | None:
    raw = (os.environ.get('TRITON_ASCEND_DEVICE_ID') or '').strip()
    if not raw:
        return None
    if not raw.isdigit():
        raise BridgeError(f'TRITON_ASCEND_DEVICE_ID must be a nonnegative decimal ID: {raw!r}')
    return str(int(raw))


def exclusive_requested() -> bool:
    raw = (os.environ.get('TRITON_ASCEND_REQUIRE_EXCLUSIVE_DEVICE') or '').strip().lower()
    return raw in {'1', 'true', 'yes', 'on'}


def _smi_cmd() -> str:
    return (
        (os.environ.get('TRITON_ASCEND_SMI') or '').strip()
        or (os.environ.get('AGENT_GATES_SMI_COMMAND') or '').strip()
        or 'npu-smi'
    )


def _run_smi(args: list[str], timeout: float = 15.0) -> str | None:
    cmd = _smi_cmd()
    resolved = shutil.which(cmd) if '/' not in cmd else (cmd if Path(cmd).exists() else None)
    if resolved is None:
        return None
    for attempt in range(len(SMI_RETRY_BACKOFF_SECONDS) + 1):
        try:
            done = subprocess.run(
                [resolved, *args], capture_output=True, text=True, timeout=timeout, check=False
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if done.returncode == 0:
            return done.stdout or ''
        if done.returncode in SMI_TRANSIENT_RETRY_CODES and attempt < len(SMI_RETRY_BACKOFF_SECONDS):
            time.sleep(SMI_RETRY_BACKOFF_SECONDS[attempt])
            continue
        return None
    return None


def _npu_id_for_physical(device: int) -> int | None:
    output = _run_smi(['info', '-m'])
    if not output:
        return None
    matches: list[int] = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 4 and all(f.isdigit() for f in fields[:4]):
            if int(fields[3]) == device:
                matches.append(int(fields[0]))
        elif len(fields) >= 3 and all(f.isdigit() for f in fields[:3]):
            if int(fields[2]) == device:
                matches.append(int(fields[0]))
    unique = sorted(set(matches))
    return unique[0] if len(unique) == 1 else None


def occupancy(resource: str) -> str:
    """Measure target NPU occupancy without exposing other tenants' PIDs or cmdlines."""
    raw_dev = resource.partition(':')[2]
    if not raw_dev.isdigit():
        return 'unknown'
    dev = int(raw_dev)
    npu_id = _npu_id_for_physical(dev)
    if npu_id is None:
        return 'unknown'
    output = _run_smi(['info', '-t', 'proc-mem', '-i', str(npu_id)])
    if not output:
        return 'unknown'
    if not re.search(rf'^\s*NPU ID\s*:\s*{npu_id}\s*$', output, re.MULTILINE):
        return 'unknown'
    idle = bool(re.search(r'^\s*No process in device\.?\s*$', output, re.MULTILINE))
    announced = len(re.findall(r'Process id\s*:', output))
    parsed = sum(1 for line in output.splitlines() if _PROC_MEM_LINE.search(line))
    if parsed == 0 and idle and announced == 0:
        return 'free'
    if parsed > 0 and not idle and parsed == announced:
        return f'shared({parsed})'
    return 'unknown'


def _lease_path() -> Path:
    value = (os.environ.get('AGENT_GATES_DEVICE_LEASE_PATH') or '').strip()
    if not value:
        raise BridgeError(
            'AGENT_GATES_DEVICE_LEASE_PATH is not set: this Recipe declares a deviceWindow'
        )
    return _abs_path(value, 'AGENT_GATES_DEVICE_LEASE_PATH')


def _lease_resource() -> str:
    value = (os.environ.get('AGENT_GATES_DEVICE_LEASE_RESOURCE') or '').strip()
    if not value:
        raise BridgeError('AGENT_GATES_DEVICE_LEASE_RESOURCE is not set')
    return value


def _lease_wait_seconds() -> float:
    value = (os.environ.get('AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS') or '').strip()
    if not value:
        return DEFAULT_WINDOW_WAIT_SECONDS
    try:
        seconds = float(value)
    except ValueError as exc:
        raise BridgeError(f'AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS is invalid: {value!r}') from exc
    if seconds <= 0:
        raise BridgeError(f'AGENT_GATES_DEVICE_LEASE_WAIT_SECONDS must be positive: {value!r}')
    return seconds


@contextlib.contextmanager
def device_window():
    """Acquire the engine-issued device lease around card work and emit window metadata."""
    path = _lease_path()
    resource = _lease_resource()
    wait = _lease_wait_seconds()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    started = time.monotonic()
    deadline = started + wait
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DeviceWindowBusy(
                        f'device lease {resource} did not open within {wait}s; another run holds it'
                    ) from None
                time.sleep(min(0.05, remaining))
        opened = time.monotonic()
        occ = occupancy(resource)
        probe_seconds = round(time.monotonic() - opened, 3)
        if exclusive_requested() and (occ.startswith('shared(') or occ == 'unknown'):
            raise DeviceWindowBusy(
                f'device {resource} occupancy is {occ} and TRITON_ASCEND_REQUIRE_EXCLUSIVE_DEVICE is set'
            )
        report = {
            'resource': resource,
            'path': str(path),
            'startedAt': _timestamp(),
            'waited': round(opened - started, 3),
            'occupancy': occ,
            'releasedAt': None,
            'probeSeconds': probe_seconds,
        }
        work_started = time.monotonic()
        try:
            yield report
        finally:
            report['heldSeconds'] = round(time.monotonic() - work_started, 3)
            report['releasedAt'] = _timestamp()
            os.close(fd)
            fd = -1
    finally:
        if fd >= 0:
            os.close(fd)


def _activation(values: dict[str, str], *, with_cann: bool) -> str:
    """Build shell prelude activating CANN (optional) then Conda."""
    lines = ['set +u']
    if with_cann:
        lines.append('source ' + shlex.quote(_required(values, 'TRITON_ASCEND_CANN_SETUP')))
    envs_path = _conda_envs_path(values)
    if envs_path:
        lines.append('export CONDA_ENVS_PATH=' + shlex.quote(envs_path))
    lines.append('source ' + shlex.quote(_required(values, 'TRITON_ASCEND_CONDA_SH')))
    lines.append('conda activate ' + shlex.quote(_required(values, 'TRITON_ASCEND_CONDA_ENV')))
    return ' && '.join(lines)


def _run_shell(
    values: dict[str, str],
    body: str,
    *,
    cwd: Path,
    timeout: float,
    log,
    with_cann: bool,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, float]:
    started = time.monotonic()
    script = 'set -o pipefail' + os.linesep + _activation(values, with_cann=with_cann) + os.linesep + body
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    try:
        result = subprocess.run(
            ['/bin/bash', '-c', script],
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        log.write((exc.output or b'').decode('utf-8', 'replace'))
        log.flush()
        raise BridgeError(f'command timed out after {timeout}s') from exc
    log.write(result.stdout.decode('utf-8', 'replace'))
    log.flush()
    return result.returncode, time.monotonic() - started


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _git_clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['GIT_OPTIONAL_LOCKS'] = '0'
    return env


def _git_head(repo: Path) -> str:
    try:
        done = subprocess.run(
            ['git', *GIT_SAFE, '-C', str(repo), 'rev-parse', 'HEAD'],
            capture_output=True, text=True, env=_git_clean_env(), timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return 'NO_GIT'
    if done.returncode != 0:
        return 'NO_GIT'
    return done.stdout.strip() or 'NO_GIT'


def _list_repo_files(root: Path) -> list[str]:
    """List files in root via git ls-files (including untracked non-ignored), or os.walk."""
    try:
        done = subprocess.run(
            ['git', *GIT_SAFE, '-C', str(root), 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
            capture_output=True, env=_git_clean_env(), timeout=120,
        )
        if done.returncode == 0:
            return sorted({os.fsdecode(name) for name in done.stdout.split(b'\0') if name})
    except (OSError, subprocess.SubprocessError):
        pass
    names: list[str] = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d != '.git']
        for name in files:
            names.append((Path(directory) / name).relative_to(root).as_posix())
    return sorted(names)


def _copy_if_changed(src: Path, dst: Path) -> None:
    if src.is_symlink():
        target = os.readlink(src)
        if dst.is_symlink() and os.readlink(dst) == target:
            return
        if dst.is_symlink() or dst.exists():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(target)
        return
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and not dst.is_symlink():
        if dst.stat().st_size == src.stat().st_size and _sha256_file(dst) == _sha256_file(src):
            return
    elif dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)
    os.utime(dst, None)


def _sync_tree_incremental(
    src_root: Path,
    dst_root: Path,
    files: list[str],
    *,
    preserve_prefixes: tuple[str, ...] = (),
) -> None:
    """Sync listed files from src_root to dst_root, preserving mtimes on unchanged files."""
    dst_root.mkdir(parents=True, exist_ok=True)
    wanted = set(files)
    for directory, dirs, existing_files in os.walk(dst_root, topdown=True, followlinks=False):
        rel_dir = Path(directory).relative_to(dst_root).as_posix()
        rel_prefix = '' if rel_dir == '.' else rel_dir + '/'
        if any(rel_dir == p or rel_prefix.startswith(p + '/') for p in preserve_prefixes):
            dirs[:] = []
            continue
        kept_dirs = []
        for d in dirs:
            if d == '.git':
                continue
            d_rel = f'{rel_prefix}{d}'
            if any(d_rel == p or d_rel.startswith(p + '/') for p in preserve_prefixes):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for f in existing_files:
            f_rel = f'{rel_prefix}{f}'
            if f_rel not in wanted:
                (Path(directory) / f).unlink(missing_ok=True)

    for rel in files:
        if any(rel == p or rel.startswith(p + '/') for p in preserve_prefixes):
            continue
        _copy_if_changed(src_root / rel, dst_root / rel)


def _prepare_stage(source: Path, work_root: Path, npu_ir_src: Path | None = None) -> Path:
    """Incrementally stage --source into WORK_ROOT/stage with an unpatched git baseline."""
    stage = work_root / 'stage'
    stage.mkdir(parents=True, exist_ok=True)
    git_env = _git_clean_env()

    stage_ir = stage / 'third_party' / 'ascend' / 'AscendNPU-IR'
    if stage_ir.is_symlink():
        stage_ir.unlink()

    # Revert any in-tree patches/symlinks created by a previous setup_patch.py run
    # before syncing fresh edits from --source.
    if (stage / '.git').is_dir():
        subprocess.run(
            ['git', *GIT_SAFE, '-C', str(stage), 'checkout', '--', '.'],
            env=git_env, capture_output=True, text=True, timeout=120,
        )
        for link_rel in (
            'compile_commands.json',
            'python/triton/backends/ascend',
            'python/triton/language/extra/tla',
            'python/triton/language/extra/cann',
            'python/triton/tools/extra/npu',
        ):
            p = stage / link_rel
            if p.is_symlink():
                p.unlink()

    files = [
        name for name in _list_repo_files(source)
        if name not in {'third_party/ascend/AscendNPU-IR', 'build', 'dist'}
        and not name.startswith(('third_party/ascend/AscendNPU-IR/', 'build/', 'dist/', 'triton_ascend.egg-info/'))
    ]
    _sync_tree_incremental(
        source,
        stage,
        files,
        preserve_prefixes=(
            'build',
            'dist',
            'triton_ascend.egg-info',
            'third_party/ascend/AscendNPU-IR',
        ),
    )

    if not (stage / '.git').is_dir():
        for cmd in (
            ['git', 'init', '-q'],
            ['git', 'add', '-A'],
            ['git', '-c', 'user.name=agent-gates', '-c', 'user.email=agent-gates@local',
             'commit', '-q', '--allow-empty', '-m', 'staged-base'],
        ):
            done = subprocess.run(cmd, cwd=str(stage), env=git_env, capture_output=True, text=True)
            if done.returncode != 0:
                raise BridgeError(f'failed to initialize staged triton-ascend git tree: {done.stderr}')
    else:
        status = subprocess.run(
            ['git', *GIT_SAFE, '-C', str(stage), 'status', '--porcelain'],
            env=git_env, capture_output=True, text=True, timeout=120,
        )
        if status.returncode != 0:
            raise BridgeError(f'failed to inspect staged triton-ascend git status: {status.stderr}')
        if status.stdout.strip():
            for cmd in (
                ['git', *GIT_SAFE, '-C', str(stage), 'add', '-A'],
                ['git', *GIT_SAFE, '-C', str(stage),
                 '-c', 'user.name=agent-gates', '-c', 'user.email=agent-gates@local',
                 'commit', '-q', '-m', 'staged-sync'],
            ):
                done = subprocess.run(cmd, env=git_env, capture_output=True, text=True)
                if done.returncode != 0:
                    raise BridgeError(f'failed to commit staged sync in {stage}: {done.stderr}')

    if npu_ir_src is not None:
        if stage_ir.is_dir() and not stage_ir.is_symlink():
            shutil.rmtree(stage_ir)
        elif stage_ir.is_symlink() or stage_ir.exists():
            stage_ir.unlink()
        stage_ir.parent.mkdir(parents=True, exist_ok=True)
        stage_ir.symlink_to(npu_ir_src.resolve())
    return stage


def _write_nproc_shim(directory: Path, jobs: str) -> Path:
    shim_dir = directory / 'shims'
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim = shim_dir / 'nproc'
    shim.write_text(f'#!/bin/sh\necho {jobs}\n', encoding='utf-8')
    shim.chmod(0o755)
    return shim_dir


def _probe_build_products(values: dict[str, str], site_pkg: Path, python_exe: Path) -> dict:
    probe_code = (
        'import json, os, pathlib, triton\n'
        'import triton.language.extra.tla as tla\n'
        'from triton._C.libtriton.ascend.ir import tla_builder\n'
        'triton_root = pathlib.Path(triton.__file__).resolve().parent\n'
        'c_dir = triton_root / "_C"\n'
        'lib = c_dir / "libtriton.so"\n'
        'opt_ok = (c_dir / "triton-opt").is_file() and os.access(c_dir / "triton-opt", os.X_OK)\n'
        'print(json.dumps({\n'
        '  "libtriton": str(lib) if lib.is_file() else "",\n'
        '  "libtritonSize": lib.stat().st_size if lib.is_file() else 0,\n'
        '  "optToolsPresent": bool(opt_ok),\n'
        '  "tritonFile": str(triton.__file__),\n'
        '  "tlaImported": tla is not None and tla_builder is not None,\n'
        '}))\n'
    )
    with tempfile.TemporaryDirectory(prefix='ta-probe-') as tmp:
        log_path = Path(tmp) / 'probe.log'
        body = os.linesep.join([
            'export TORCH_DEVICE_BACKEND_AUTOLOAD=0',
            'export ASCEND_RT_VISIBLE_DEVICES=""',
            'export PYTHONPATH=' + shlex.quote(str(site_pkg)) + ':"${PYTHONPATH:-}"',
            shlex.quote(str(python_exe)) + ' -c ' + shlex.quote(probe_code),
        ])
        with log_path.open('w', encoding='utf-8') as log:
            rc, _ = _run_shell(values, body, cwd=Path('/tmp'), timeout=180, log=log, with_cann=False)
        if rc != 0:
            return {'rc': rc, 'ok': False, 'tail': log_path.read_text(errors='replace')[-1000:]}
        lines = [line.strip() for line in log_path.read_text(errors='replace').splitlines() if line.strip()]
        for line in reversed(lines):
            if line.startswith('{') and line.endswith('}'):
                try:
                    data = json.loads(line)
                    data['rc'] = 0
                    data['ok'] = True
                    return data
                except ValueError:
                    pass
    return {'rc': 1, 'ok': False}


def build(values: dict[str, str], source: Path, timeout: float) -> tuple[int, dict]:
    """Incrementally stage and build triton-ascend into isolated WORK_ROOT/site-packages."""
    py = _python_executable(values)
    work_root = _validate_work_root(values, source)
    work_root.mkdir(parents=True, exist_ok=True)
    jobs = ninja_jobs(values)
    ljobs = link_jobs(values)
    llvm_dir = _required_dir(values, 'TRITON_ASCEND_LLVM_SYSPATH')
    npu_ir_src = _resolve_ascendnpu_ir_src(values, source)
    build_ut = on_off_flag(values, 'TRITON_ASCEND_BUILD_UT', 'OFF')
    cmake_bin = (values.get('TRITON_ASCEND_CMAKE_BIN') or '').strip()
    bisheng_bin = (values.get('TRITON_ASCEND_BISHENGIR_BIN') or '').strip()
    b_subdir = build_subdir(values)

    stage = _prepare_stage(source, work_root, npu_ir_src=npu_ir_src)
    build_dir = work_root / b_subdir
    cmake_inputs_file = work_root / '.cmake-inputs.json'
    cmake_inputs = {
        'llvmSyspath': str(llvm_dir.resolve()),
        'ascendNpuIrSrc': str(npu_ir_src.resolve()),
        'buildUt': build_ut,
        'python': str(py.resolve()),
    }
    prev_inputs = None
    if cmake_inputs_file.is_file():
        try:
            prev_inputs = json.loads(cmake_inputs_file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            prev_inputs = None
    if prev_inputs != cmake_inputs and build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake_inputs_file.write_text(
        json.dumps(cmake_inputs, indent=2, sort_keys=True) + os.linesep, encoding='utf-8'
    )
    wheel_dir = work_root / 'wheels'
    wheel_dir.mkdir(parents=True, exist_ok=True)
    site_pkg = _isolated_site_packages(work_root)
    logs_dir = work_root / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    build_tmp = work_root / 'tmp'
    build_tmp.mkdir(parents=True, exist_ok=True)
    triton_home = work_root / 'triton_home'
    triton_home.mkdir(parents=True, exist_ok=True)
    triton_cache = work_root / 'triton_cache'
    triton_cache.mkdir(parents=True, exist_ok=True)
    shim_dir = _write_nproc_shim(work_root, jobs)

    extra_path = [str(shim_dir)]
    if cmake_bin:
        extra_path.insert(0, str(Path(cmake_bin).parent))
    if bisheng_bin:
        extra_path.append(bisheng_bin)

    use_ccache = 'true' if _find_tool('ccache', [py.parent]) else 'false'
    cmake_append = f'-DTRITON_BUILD_UT={build_ut} -DASCENDNPU_IR_SRC_DIR={npu_ir_src}'

    build_log = logs_dir / 'build.log'
    started = time.monotonic()
    with build_log.open('w', encoding='utf-8') as log:
        for old_whl in wheel_dir.glob('triton_ascend-*.whl'):
            old_whl.unlink(missing_ok=True)
        statements = [
            'export PATH=' + shlex.quote(os.pathsep.join(extra_path)) + ':"$PATH"',
            'export LLVM_SYSPATH=' + shlex.quote(str(llvm_dir)),
            'export TRITON_HOME=' + shlex.quote(str(triton_home)),
            'export TRITON_OFFLINE_BUILD=1',
            'export TRITON_BUILD_PROTON=OFF',
            'export TRITON_BUILD_TD=OFF',
            'export TRITON_BUILD_NPUIR=OFF',
            f'export TRITON_BUILD_WITH_CCACHE={use_ccache}',
            'export TRITON_BUILD_WITH_CLANG_LLD=true',
            'export TRITON_WHEEL_NAME=triton_ascend',
            'export TRITON_BUILD_DIR=' + shlex.quote(str(build_dir)),
            'export TRITON_APPEND_CMAKE_ARGS=' + shlex.quote(cmake_append),
            f'export MAX_JOBS={jobs}',
            f'export CMAKE_BUILD_PARALLEL_LEVEL={jobs}',
            f'export TRITON_PARALLEL_LINK_JOBS={ljobs}',
            'export TMPDIR=' + shlex.quote(str(build_tmp)),
            'export TEMP=' + shlex.quote(str(build_tmp)),
            'export TMP=' + shlex.quote(str(build_tmp)),
            'export TRITON_CACHE_DIR=' + shlex.quote(str(triton_cache)),
            (
                f'{shlex.quote(str(py))} -m pip wheel . --verbose '
                f'--no-build-isolation --no-deps --wheel-dir {shlex.quote(str(wheel_dir))}'
            ),
        ]
        rc, _ = _run_shell(
            values, os.linesep.join(statements), cwd=stage, timeout=timeout, log=log, with_cann=False
        )
        if rc == 0:
            wheels = sorted(wheel_dir.glob('triton_ascend-*.whl'))
            if not wheels:
                rc = 1
                log.write('triton_ascend wheel not produced\n')
            else:
                if site_pkg.exists():
                    shutil.rmtree(site_pkg)
                site_pkg.mkdir(parents=True, exist_ok=True)
                install_cmd = (
                    f'{shlex.quote(str(py))} -m pip install --no-deps --no-index '
                    f'--target {shlex.quote(str(site_pkg))} {shlex.quote(str(wheels[-1]))}'
                )
                rc, _ = _run_shell(
                    values, install_cmd, cwd=work_root, timeout=min(timeout, 300.0), log=log, with_cann=False
                )

    build_seconds = round(time.monotonic() - started, 3)
    if rc != 0:
        print(f'{PROG}: build failed rc={rc}; see {build_log}', file=sys.stderr)
        sys.stderr.write(build_log.read_text(errors='replace')[-4000:])

    probe = _probe_build_products(values, site_pkg, py) if rc == 0 else {'ok': False}
    if rc == 0 and not probe.get('ok'):
        print(f'{PROG}: post-install probe failed', file=sys.stderr)
        if probe.get('tail'):
            sys.stderr.write(probe['tail'] + '\n')

    lib_path = Path(probe.get('libtriton', '')) if probe.get('libtriton') else None
    native_ok = bool(lib_path and lib_path.is_file() and probe.get('libtritonSize', 0) > (1 << 20))
    opt_ok = bool(probe.get('optToolsPresent'))
    imported_ok = bool(probe.get('ok'))
    tla_ok = bool(probe.get('tlaImported'))
    triton_file = probe.get('tritonFile', '')
    isolated_ok = bool(triton_file and Path(triton_file).resolve().is_relative_to(site_pkg.resolve()))
    succeeded = rc == 0 and native_ok and opt_ok and imported_ok and tla_ok and isolated_ok

    if succeeded:
        stamp = {
            'adapter': 'triton-ascend',
            'gitHead': _git_head(source),
            'ascendNpuIrSrc': str(npu_ir_src),
            'python': str(py),
            'sitePackages': str(site_pkg),
            'jobs': int(jobs),
            'libtritonSha256': _sha256_file(lib_path),
            'builtAt': _timestamp(),
        }
        (work_root / 'build-stamp.json').write_text(
            json.dumps(stamp, indent=2, sort_keys=True) + os.linesep, encoding='utf-8'
        )

    observations = {
        'exitCodeZero': bool(succeeded),
        'nativeLibraryPresent': native_ok,
        'optToolsPresent': opt_ok,
        'tritonImported': imported_ok,
        'tlaImported': tla_ok,
        'isolatedInstallOk': isolated_ok,
        'jobs': int(jobs),
        'workRoot': str(work_root),
        'buildLog': str(build_log),
        'buildSeconds': build_seconds,
    }
    return (0 if succeeded else (rc or 1)), observations


def _junit_counts(path: Path) -> dict[str, int] | None:
    try:
        root = ET.parse(str(path)).getroot()
    except (OSError, ET.ParseError):
        return None
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    if not suites:
        return None
    collected = passed = failed = skipped = 0
    for suite in suites:
        for case in suite.iter('testcase'):
            collected += 1
            if case.find('failure') is not None or case.find('error') is not None:
                failed += 1
            elif case.find('skipped') is not None:
                skipped += 1
            else:
                passed += 1
    return {'collected': collected, 'passed': passed, 'failed': failed, 'skipped': skipped}


def _cpu_observations(succeeded: bool, collected: int, passed: int, failed: int, skipped: int, tests: list[str]) -> dict:
    return {
        'exitCodeZero': bool(succeeded),
        'testsCollected': collected,
        'testsPassed': passed,
        'testsFailed': failed,
        'testsSkipped': skipped,
        'notAllSkipped': collected > 0 and skipped < collected,
        'testsCollectedPositive': collected > 0,
        'testPaths': tests,
    }


def _check_built_artifacts(work_root: Path) -> Path:
    site_pkg = _isolated_site_packages(work_root)
    lib = site_pkg / 'triton' / '_C' / 'libtriton.so'
    if not lib.is_file():
        raise BridgeError(
            f'isolated triton-ascend build missing at {lib}; run triton-ascend-build first'
        )
    return site_pkg


def cpu_tests(values: dict[str, str], source: Path, timeout: float) -> tuple[int, dict]:
    """Run Host/CPU pytest suite (default offline TLA IR checks) against isolated build."""
    py = _python_executable(values)
    work_root = _validate_work_root(values, source)
    site_pkg = _check_built_artifacts(work_root)
    tests = _relative_test_paths(
        values, 'TRITON_ASCEND_CPU_TESTS', source, defaults=DEFAULT_CPU_TESTS, require_exists=True
    )
    bisheng_bin = (values.get('TRITON_ASCEND_BISHENGIR_BIN') or '').strip()

    with tempfile.TemporaryDirectory(prefix='ta-cpu-') as tmp:
        tmp_path = Path(tmp)
        report = tmp_path / 'junit.xml'
        log_path = tmp_path / 'pytest.log'
        statements = [
            'export TORCH_DEVICE_BACKEND_AUTOLOAD=0',
            'export ASCEND_RT_VISIBLE_DEVICES=""',
            'export TLA_TEST_STAGE=ir',
            'export TMPDIR=' + shlex.quote(str(tmp_path)),
            'export TEMP=' + shlex.quote(str(tmp_path)),
            'export TMP=' + shlex.quote(str(tmp_path)),
            'export PYTHONPATH=' + shlex.quote(str(site_pkg)) + ':"${PYTHONPATH:-}"',
        ]
        if bisheng_bin:
            statements.append('export PATH=' + shlex.quote(bisheng_bin) + ':"$PATH"')
        statements.append(
            ' '.join(
                [shlex.quote(str(py)), '-m', 'pytest']
                + [shlex.quote(t) for t in tests]
                + ['-p', 'no:cacheprovider', '--junit-xml=' + shlex.quote(str(report))]
            )
        )
        with log_path.open('w', encoding='utf-8') as log:
            try:
                rc, _ = _run_shell(
                    values, os.linesep.join(statements), cwd=source, timeout=timeout, log=log, with_cann=True
                )
            except BridgeError:
                print(f'{PROG}: cpu pytest timed out', file=sys.stderr)
                return 1, _cpu_observations(False, 0, 0, 0, 0, tests)

        counts = _junit_counts(report)
        if counts is None:
            print(f'{PROG}: no readable JUnit report at {report}', file=sys.stderr)
            sys.stderr.write(log_path.read_text(errors='replace')[-4000:])
            return 1, _cpu_observations(False, 0, 0, 0, 0, tests)

        collected, passed, failed, skipped = (
            counts['collected'], counts['passed'], counts['failed'], counts['skipped']
        )
        ok = rc == 0 and collected > 0 and skipped < collected and failed == 0
        if not ok:
            sys.stderr.write(log_path.read_text(errors='replace')[-4000:])
        return (0 if ok else (rc or 1)), _cpu_observations(ok, collected, passed, failed, skipped, tests)


DEVICE_PROBE = r"""
import json, pathlib, sys
facts = {
    "tritonImported": False,
    "tlaImported": False,
    "isolatedInstallOk": False,
    "npuAvailable": False,
    "deviceCountOne": False,
    "tensorOnDevice": False,
    "numericalOk": False,
    "synchronizeOk": False,
    "deviceMemoryPositive": False,
}
try:
    import torch, torch_npu  # noqa: F401
    import triton
    import triton.language.extra.tla as tla
    from triton._C.libtriton.ascend.ir import tla_builder
    facts["tritonImported"] = True
    facts["tlaImported"] = tla is not None and tla_builder is not None
    expected_root = pathlib.Path(sys.argv[1]).resolve()
    facts["isolatedInstallOk"] = pathlib.Path(triton.__file__).resolve().is_relative_to(expected_root)

    avail = bool(torch.npu.is_available())
    facts["npuAvailable"] = avail
    count = int(torch.npu.device_count()) if avail else 0
    facts["deviceCountOne"] = (count == 1)
    if avail and count >= 1:
        torch.npu.set_device(0)
        torch.npu.reset_peak_memory_stats(0)
        probe_t = torch.rand((4,)).npu()
        facts["tensorOnDevice"] = (probe_t.device.type == "npu")
        a = torch.linspace(1.0, 16.0, 16, dtype=torch.float32).npu()
        b = torch.linspace(0.5, 8.0, 16, dtype=torch.float32).npu()
        vec_ok = torch.allclose((a + b).cpu(), a.cpu() + b.cpu(), atol=1e-5, rtol=1e-5)
        m1 = torch.randn((32, 64), dtype=torch.bfloat16).npu()
        m2 = torch.randn((64, 32), dtype=torch.bfloat16).npu()
        mm = torch.matmul(m1, m2)
        torch.npu.synchronize()
        facts["synchronizeOk"] = True
        mm_ref = torch.matmul(m1.cpu().float(), m2.cpu().float())
        mm_ok = torch.allclose(mm.cpu().float(), mm_ref, atol=1e-1, rtol=1e-1)
        facts["numericalOk"] = bool(vec_ok and mm_ok)
        facts["deviceMemoryPositive"] = int(torch.npu.max_memory_allocated(0)) > 0
except Exception as exc:
    print(f"device probe error: {exc}", file=sys.stderr)
print(json.dumps(facts))
"""


def device_run(values: dict[str, str], source: Path, timeout: float) -> tuple[int, dict]:
    """Run windowed NPU verification and optional triton-ascend device tests."""
    dev = device_id()
    if dev is None:
        raise BridgeError('TRITON_ASCEND_DEVICE_ID or --device-id is required for device gate')
    py = _python_executable(values)
    work_root = _validate_work_root(values, source)
    site_pkg = _check_built_artifacts(work_root)
    tests = _relative_test_paths(
        values, 'TRITON_ASCEND_DEVICE_TESTS', source, defaults=(), require_exists=True
    )
    mode = device_test_mode(values)
    bisheng_bin = (values.get('TRITON_ASCEND_BISHENGIR_BIN') or '').strip()

    probe_facts: dict = {}
    device_tests_passed = 0
    device_tests_failed = 0
    tests_ok = True

    with device_window() as window, tempfile.TemporaryDirectory(prefix='ta-dev-') as tmp:
        tmp_path = Path(tmp)
        ascend_work = tmp_path / 'ascend_work'
        triton_cache = tmp_path / 'triton_cache'
        ascend_work.mkdir(parents=True, exist_ok=True)
        triton_cache.mkdir(parents=True, exist_ok=True)

        common_env_lines = [
            f'export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(dev)}',
            'export DEVICE_ID=0',
            'export NPU_ID=0',
            'export TMPDIR=' + shlex.quote(str(tmp_path)),
            'export TEMP=' + shlex.quote(str(tmp_path)),
            'export TMP=' + shlex.quote(str(tmp_path)),
            'export ASCEND_WORK_PATH=' + shlex.quote(str(ascend_work)),
            'export TRITON_CACHE_DIR=' + shlex.quote(str(triton_cache)),
            'export TLA_TEST_STAGE=run',
            'export PYTHONPATH=' + shlex.quote(str(site_pkg)) + ':"${PYTHONPATH:-}"',
        ]
        if bisheng_bin:
            common_env_lines.append('export PATH=' + shlex.quote(bisheng_bin) + ':"$PATH"')

        probe_log = tmp_path / 'probe.log'
        probe_body = os.linesep.join(
            common_env_lines + [f'{shlex.quote(str(py))} -c {shlex.quote(DEVICE_PROBE)} {shlex.quote(str(site_pkg))}']
        )
        with probe_log.open('w', encoding='utf-8') as log:
            probe_rc, _ = _run_shell(
                values, probe_body, cwd=source, timeout=min(timeout, 300.0), log=log, with_cann=True
            )
        for line in reversed(probe_log.read_text(errors='replace').splitlines()):
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                try:
                    probe_facts = json.loads(line)
                    break
                except ValueError:
                    pass
        probe_ok = probe_rc == 0 and all(
            probe_facts.get(k) is True
            for k in (
                'tritonImported',
                'tlaImported',
                'isolatedInstallOk',
                'npuAvailable',
                'deviceCountOne',
                'tensorOnDevice',
                'numericalOk',
                'synchronizeOk',
                'deviceMemoryPositive',
            )
        )
        if not probe_ok:
            sys.stderr.write(probe_log.read_text(errors='replace')[-4000:])

        for idx, rel_test in enumerate(tests):
            test_path = source / rel_test
            run_pytest = mode == 'pytest' or (mode == 'auto' and (test_path.is_dir() or rel_test.endswith('.py')))
            if mode == 'script':
                run_pytest = False
            test_log = tmp_path / f'device_test_{idx}.log'
            if run_pytest:
                junit = tmp_path / f'device_junit_{idx}.xml'
                cmd = (
                    f'{shlex.quote(str(py))} -m pytest {shlex.quote(rel_test)} '
                    f'-p no:cacheprovider --junit-xml={shlex.quote(str(junit))}'
                )
            else:
                cmd = f'{shlex.quote(str(py))} {shlex.quote(rel_test)}'
            body = os.linesep.join(common_env_lines + [cmd])
            with test_log.open('w', encoding='utf-8') as log:
                t_rc, _ = _run_shell(values, body, cwd=source, timeout=timeout, log=log, with_cann=True)
            if run_pytest:
                counts = _junit_counts(junit)
                t_ok = bool(t_rc == 0 and counts and counts['collected'] > 0 and counts['failed'] == 0 and counts['skipped'] < counts['collected'])
            else:
                t_ok = t_rc == 0
            if t_ok:
                device_tests_passed += 1
            else:
                device_tests_failed += 1
                tests_ok = False
                sys.stderr.write(test_log.read_text(errors='replace')[-4000:])

    succeeded = probe_ok and tests_ok
    observations = {
        'exitCodeZero': bool(succeeded),
        'tritonImported': bool(probe_facts.get('tritonImported')),
        'tlaImported': bool(probe_facts.get('tlaImported')),
        'isolatedInstallOk': bool(probe_facts.get('isolatedInstallOk')),
        'npuAvailable': bool(probe_facts.get('npuAvailable')),
        'deviceCountOne': bool(probe_facts.get('deviceCountOne')),
        'tensorOnDevice': bool(probe_facts.get('tensorOnDevice')),
        'numericalOk': bool(probe_facts.get('numericalOk')),
        'synchronizeOk': bool(probe_facts.get('synchronizeOk')),
        'deviceMemoryPositive': bool(probe_facts.get('deviceMemoryPositive')),
        'windowOpened': window.get('startedAt') is not None,
        'windowReleased': window.get('releasedAt') is not None,
        'occupancyRecorded': window.get('occupancy') in {'free', 'unknown'} or str(window.get('occupancy', '')).startswith('shared('),
        'deviceWindow': window,
        'deviceTestsRun': len(tests),
        'deviceTestsPassed': device_tests_passed,
        'deviceTestsFailed': device_tests_failed,
    }
    return (0 if succeeded else 1), observations


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    timeout = None
    if '--timeout' in args:
        idx = args.index('--timeout')
        try:
            timeout = float(args[idx + 1])
        except (IndexError, ValueError):
            _die(2, f'{PROG}: --timeout needs a number of seconds')
        del args[idx:idx + 2]

    try:
        values = machine_values()
        source = Path.cwd()
        if '--check-config-build' in args:
            return check_config_build(values, source)
        if '--check-config-cpu' in args:
            return check_config_cpu(values, source)
        if '--check-config-device' in args:
            return check_config_device(values, source)
        if '--build' in args:
            rc, observations = build(values, source, timeout or DEFAULT_TIMEOUT)
            print(json.dumps(observations))
            return rc
        if '--cpu' in args:
            rc, observations = cpu_tests(values, source, timeout or DEFAULT_CPU_TIMEOUT)
            print(json.dumps(observations))
            return rc
        if '--device' in args:
            rc, observations = device_run(values, source, timeout or DEFAULT_DEVICE_TIMEOUT)
            print(json.dumps(observations))
            return rc
    except BridgeError as exc:
        _die(75, f'{PROG}: {exc}')

    _die(
        2,
        f'usage: {PROG} (--build | --cpu | --device | --check-config-build | '
        f'--check-config-cpu | --check-config-device) [--timeout SECONDS]',
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
