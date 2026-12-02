"""Shared host-local execution, environment, and Ascend NPU helpers for adapters."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time

from . import locking

BLOCKED_ENV = 75
SMI_TRANSIENT_RETRY_CODES = frozenset({215})
SMI_RETRY_BACKOFF_SECONDS = (0.15, 0.35)

SAFE_BUILD_SUBDIR = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_PROC_MEM_LINE = re.compile(
    r"Process id\s*:\s*(\d+)\s+Process name\s*:\s*(.*?)\s+Process memory\(MB\)\s*:\s*(\d+)"
)
_INFO_SUMMARY_MULTI = re.compile(r"^(\d+)\s+\S+$")
_INFO_PROC_NPU = re.compile(r"^(\d+)(?:\s+\d+)?$")
_INFO_NO_PROC_FOR_NPU = re.compile(
    r"\bno running processes found in npu\s+(\d+)\b", re.IGNORECASE
)


class BlockedEnv(RuntimeError):
    """Raised when the host machine or NPU card cannot run a gate (exit 75)."""


def smi_command(explicit: str | None = None) -> str:
    """Resolve the npu-smi executable name or path."""
    return explicit or os.environ.get("AGENT_GATES_SMI_COMMAND") or "npu-smi"


def parse_env_file(
    path: Path,
    allowed_keys: tuple[str, ...] | frozenset[str] | set[str],
    *,
    allow_empty: bool = False,
) -> dict[str, str]:
    """Strictly parse a plain-data adapter env.sh without executing shell code."""
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"machine env file must be a regular non-symlink file: {candidate}")
    try:
        raw_text = candidate.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read machine env file {candidate}: {exc}") from exc

    allowed = set(allowed_keys)
    values: dict[str, str] = {}
    for lineno, raw_line in enumerate(raw_text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if not match:
            raise ValueError(
                f"{candidate}:{lineno}: expected KEY=VALUE assignment, got {stripped[:80]!r}"
            )
        key, raw_value = match.group(1), match.group(2).strip()
        if key not in allowed:
            raise ValueError(f"{candidate}:{lineno}: unknown configuration key {key}")
        if key in values:
            raise ValueError(f"{candidate}:{lineno}: duplicate key {key}")
        if raw_value == "":
            value = ""
        else:
            if not (raw_value.startswith("'") or raw_value.startswith('"')):
                if any(token in raw_value for token in ("$(", "`", ";", "|", "&")):
                    raise ValueError(f"{candidate}:{lineno}: shell metacharacters forbidden for {key}")
            try:
                tokens = shlex.split(raw_value, comments=True, posix=True)
            except ValueError as exc:
                raise ValueError(f"{candidate}:{lineno}: invalid quoting for {key}: {exc}") from exc
            if len(tokens) > 1:
                raise ValueError(
                    f"{candidate}:{lineno}: {key} value must be a single token (quote spaces)"
                )
            value = tokens[0] if tokens else ""
        if "\n" in value or "\r" in value or "\x00" in value:
            raise ValueError(f"{candidate}:{lineno}: {key} must be single-line")
        values[key] = value

    if not allow_empty and not values:
        raise ValueError(f"machine env file is empty: {candidate}")
    return values


def resolve_env_file(env_var: str, adapter_dir: Path) -> Path | None:
    """Resolve the explicit selector env var or fall back to sibling env.sh."""
    explicit = os.environ.get(env_var, "").strip()
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            raise ValueError(f"{env_var} must be an absolute path: {explicit}")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{env_var} does not name an existing regular file: {explicit}")
        return path.resolve()
    sibling = Path(adapter_dir) / "env.sh"
    if sibling.exists() or sibling.is_symlink():
        if sibling.is_symlink() or not sibling.is_file():
            raise ValueError(f"sibling env file must be a regular non-symlink file: {sibling}")
        return sibling.resolve()
    return None


def validate_build_subdir(value: str | None, *, default: str = "build") -> str:
    """Validate a single safe build subdirectory component."""
    if value is None:
        return default
    if not value or not SAFE_BUILD_SUBDIR.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"invalid build subdirectory name: {value!r}")
    return value


def validate_ninja_jobs(value: str | None) -> int | None:
    """Validate an optional NINJA_JOBS value."""
    if value is None or value == "":
        return None
    if not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError(f"NINJA_JOBS must be a positive integer, got {value!r}")
    jobs = int(value)
    if jobs < 1 or jobs > 256:
        raise ValueError(f"NINJA_JOBS out of range [1, 256]: {jobs}")
    return jobs


def _run_smi(args: list[str], *, smi_cmd: str | None = None, timeout: float = 15.0) -> str:
    cmd = smi_command(smi_cmd)
    resolved = shutil.which(cmd) if "/" not in cmd else (cmd if Path(cmd).exists() else None)
    if resolved is None:
        raise BlockedEnv(f"Ascend SMI tool not found on host: {cmd}")
    for attempt in range(len(SMI_RETRY_BACKOFF_SECONDS) + 1):
        run_kwargs: dict = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "check": False,
        }
        if args == ["info"] and "ASCEND_RT_VISIBLE_DEVICES" in os.environ:
            run_kwargs["env"] = {
                k: v for k, v in os.environ.items() if k != "ASCEND_RT_VISIBLE_DEVICES"
            }
        try:
            completed = subprocess.run([resolved, *args], **run_kwargs)
        except (OSError, subprocess.SubprocessError) as exc:
            raise BlockedEnv(f"{cmd} {' '.join(args)} failed: {exc}") from exc
        if completed.returncode == 0:
            return completed.stdout or ""
        if (
            completed.returncode in SMI_TRANSIENT_RETRY_CODES
            and attempt < len(SMI_RETRY_BACKOFF_SECONDS)
        ):
            time.sleep(SMI_RETRY_BACKOFF_SECONDS[attempt])
            continue
        detail = (completed.stderr or completed.stdout or "").strip()[:300]
        raise BlockedEnv(f"{cmd} {' '.join(args)} exited {completed.returncode}: {detail}")
    raise AssertionError("unreachable")


def npu_id_of_physical(device: int, *, smi_cmd: str | None = None) -> int:
    """Map a logical/physical Ascend device index to its npu-smi NPU ID."""
    output = _run_smi(["info", "-m"], smi_cmd=smi_cmd)
    matches: list[int] = []
    for line in output.splitlines():
        fields = line.split()
        # 5-column layout (e.g. Ascend950PR): NPU ID, Slot ID, Chip ID, Chip Phy-ID, Chip Name
        if len(fields) >= 4 and all(f.isdigit() for f in fields[:4]):
            if int(fields[3]) == device:
                matches.append(int(fields[0]))
        # 4-column layout (no Slot ID): NPU ID, Chip ID, Chip Phy-ID, Chip Name
        elif len(fields) >= 3 and all(f.isdigit() for f in fields[:3]):
            if int(fields[2]) == device:
                matches.append(int(fields[0]))
    unique = sorted(set(matches))
    if not unique:
        raise BlockedEnv(f"no Ascend NPU mapped for device index {device} in `npu-smi info -m`")
    if len(unique) > 1:
        raise BlockedEnv(
            f"physical device {device} is claimed by multiple npu-smi NPU IDs {unique}"
        )
    return unique[0]


def is_proc_mem_unsupported(
    returncode: int | None,
    stdout: str = "",
    stderr: str = "",
) -> bool:
    """Return True when ``npu-smi info -t proc-mem`` fails due to an unsupported query."""
    if returncode is None or returncode == 0 or returncode in SMI_TRANSIENT_RETRY_CODES:
        return False
    if returncode == 207:
        return True
    text = f"{stdout}\n{stderr}".lower()
    if "does not support" in text or "not supported" in text:
        return True
    return "proc-mem" in text and (
        "failed to query" in text or "unsupported" in text or "not support" in text
    )


def _is_proc_mem_unsupported_error(message: str) -> bool:
    low = message.lower()
    if re.search(r"\bexited\s+207\b", low):
        return True
    if "does not support" in low or "not supported" in low:
        return True
    return "proc-mem" in low and (
        "failed to query" in low or "unsupported" in low or "not support" in low
    )


def parse_processes_from_info(output: str, npu_id: int) -> list[dict[str, str]]:
    """Parse per-NPU process rows strictly for ``npu_id`` from ``npu-smi info`` output."""
    summary_npu_ids: set[int] = set()
    in_process_table = False
    process_table_seen = False
    npu_seen_in_proc_table = False
    idle_for_npu = False
    processes: list[dict[str, str]] = []

    for raw_line in output.splitlines():
        if "|" not in raw_line:
            continue
        cells = [cell.strip() for cell in raw_line.split("|")]

        if not in_process_table:
            if "Process id" in raw_line:
                in_process_table = True
                process_table_seen = True
                continue
            no_proc_match = _INFO_NO_PROC_FOR_NPU.search(raw_line)
            if no_proc_match:
                process_table_seen = True
                if int(no_proc_match.group(1)) == npu_id:
                    idle_for_npu = True
                    npu_seen_in_proc_table = True
                continue
            if len(cells) >= 4 and cells[1].isdigit() and cells[2] and not cells[2].isdigit():
                summary_npu_ids.add(int(cells[1]))
            elif len(cells) >= 3:
                multi = _INFO_SUMMARY_MULTI.fullmatch(cells[1])
                if multi and cells[2]:
                    summary_npu_ids.add(int(multi.group(1)))
            continue

        if "Process id" in raw_line:
            continue
        no_proc_match = _INFO_NO_PROC_FOR_NPU.search(raw_line)
        if no_proc_match:
            if int(no_proc_match.group(1)) == npu_id:
                idle_for_npu = True
                npu_seen_in_proc_table = True
            continue

        if len(cells) < 2:
            continue
        npu_match = _INFO_PROC_NPU.fullmatch(cells[1])
        if not npu_match:
            continue
        row_npu = int(npu_match.group(1))
        if row_npu != npu_id:
            continue
        npu_seen_in_proc_table = True
        if len(cells) < 5 or not cells[2].isdigit() or not cells[4].isdigit():
            raise BlockedEnv(
                f"cannot determine NPU occupancy on NPU ID {npu_id}: "
                f"unparseable process row in `npu-smi info`: {raw_line.strip()[:160]}"
            )
        processes.append(
            {
                "pid": cells[2],
                "name": cells[3] or "<unknown>",
                "memoryMb": cells[4],
            }
        )

    if not process_table_seen:
        raise BlockedEnv(
            f"cannot determine NPU occupancy on NPU ID {npu_id}: "
            "`npu-smi info` output had no process table"
        )
    if npu_id not in summary_npu_ids and not npu_seen_in_proc_table:
        raise BlockedEnv(
            f"cannot determine NPU occupancy: `npu-smi info` output did not report NPU ID {npu_id}"
        )
    if idle_for_npu and processes:
        raise BlockedEnv(
            f"cannot determine NPU occupancy on NPU ID {npu_id}: "
            "conflicting idle and active process rows in `npu-smi info`"
        )
    return processes


def processes_on(device: int, *, smi_cmd: str | None = None) -> tuple[list[dict[str, str]], int]:
    """Return active device compute processes (handling blank process names cleanly)."""
    npu_id = npu_id_of_physical(device, smi_cmd=smi_cmd)
    try:
        output = _run_smi(["info", "-t", "proc-mem", "-i", str(npu_id)], smi_cmd=smi_cmd)
    except BlockedEnv as exc:
        if not _is_proc_mem_unsupported_error(str(exc)):
            raise
        info_output = _run_smi(["info"], smi_cmd=smi_cmd)
        return parse_processes_from_info(info_output, npu_id), npu_id
    if not re.search(rf"^\s*NPU ID\s*:\s*{npu_id}\s*$", output, re.MULTILINE):
        raise BlockedEnv(
            f"cannot determine NPU occupancy: proc-mem output did not report NPU ID {npu_id}"
        )
    idle = bool(re.search(r"^\s*No process in device\.?\s*$", output, re.MULTILINE))
    announced = len(re.findall(r"Process id\s*:", output))
    processes: list[dict[str, str]] = []
    for line in output.splitlines():
        match = _PROC_MEM_LINE.search(line)
        if not match:
            continue
        pid = match.group(1)
        name = match.group(2).strip() or "<unknown>"
        memory_mb = match.group(3)
        processes.append({"pid": pid, "name": name, "memoryMb": memory_mb})
    if not (
        (processes and not idle and len(processes) == announced)
        or (not processes and idle and announced == 0)
    ):
        raise BlockedEnv(
            f"cannot determine NPU occupancy on NPU ID {npu_id}: "
            f"parsed {len(processes)}/{announced} process rows (idle={idle})"
        )
    return processes, npu_id


def check_device_ready(
    device: int,
    *,
    exclusive: bool = False,
    smi_cmd: str | None = None,
) -> dict:
    """Inspect device occupancy and enforce exclusivity when requested."""
    processes, npu_id = processes_on(device, smi_cmd=smi_cmd)
    if exclusive and processes:
        summary = ", ".join(f"pid={p['pid']}({p['name']},{p['memoryMb']}MB)" for p in processes[:6])
        raise BlockedEnv(f"Ascend device {device} (npu {npu_id}) is busy: {summary}")
    return {"device": device, "npuId": npu_id, "processes": processes}


@contextmanager
def device_window(
    lock_root: Path,
    device: int,
    *,
    exclusive: bool = False,
    smi_cmd: str | None = None,
    wait_seconds: float = 0.0,
):
    """Acquire an advisory flock on npu-<device>.lock and check occupancy."""
    directory = Path(lock_root)
    shared = locking.is_shared_device_lock_root(directory)
    lock_path = directory / f"npu-{device}.lock"
    fd = locking.open_lock_file(lock_path, shared=shared)
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise BlockedEnv(
                        f"device window lock busy for device {device}: {lock_path}"
                    ) from exc
                time.sleep(0.05)
        info = check_device_ready(device, exclusive=exclusive, smi_cmd=smi_cmd)
        yield info
    finally:
        os.close(fd)


def build_host_bash_script(
    command: str,
    *,
    cann_setup: Path | str | None = None,
    conda_sh: Path | str | None = None,
    conda_env: str | None = None,
    extra_path: list[str] | None = None,
) -> str:
    """Assemble a non-login bash command that sources CANN and activates Conda cleanly."""
    lines = ["set -e"]
    if extra_path:
        joined = os.pathsep.join(extra_path)
        lines.append(f'export PATH={shlex.quote(joined)}${{PATH:+:$PATH}}')
    if cann_setup:
        lines.append("set +u")
        lines.append(f"source {shlex.quote(str(cann_setup))}")
    if conda_env:
        if conda_sh:
            lines.append("set +u")
            lines.append(f"source {shlex.quote(str(conda_sh))}")
            lines.append(f"conda activate {shlex.quote(str(conda_env))}")
        else:
            env_path = Path(conda_env)
            if env_path.is_absolute() and (env_path / "bin").is_dir():
                lines.append(f'export PATH={shlex.quote(str(env_path / "bin"))}:"$PATH"')
            else:
                lines.append(
                    'CONDA_BASE=$(conda info --base 2>/dev/null) || { echo "conda unavailable" >&2; exit 75; }'
                )
                lines.append('source "$CONDA_BASE/etc/profile.d/conda.sh"')
                lines.append(f"conda activate {shlex.quote(str(conda_env))}")
    lines.append(command)
    return "\n".join(lines)


def run_host_bash(
    command: str,
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    cann_setup: Path | str | None = None,
    conda_sh: Path | str | None = None,
    conda_env: str | None = None,
    timeout: float = 600.0,
    extra_path: list[str] | None = None,
    isolate_temp: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a host bash script cleanly in its own process group with temp isolation."""
    script = build_host_bash_script(
        command,
        cann_setup=cann_setup,
        conda_sh=conda_sh,
        conda_env=conda_env,
        extra_path=extra_path,
    )
    run_env = dict(os.environ if env is None else env)
    temp_ctx = tempfile.TemporaryDirectory(prefix="agent-gates-host-") if isolate_temp else None
    try:
        if temp_ctx is not None:
            temp_root = Path(temp_ctx.name)
            ascend_work = temp_root / "ascend_work"
            ascend_work.mkdir(parents=True, exist_ok=True)
            for key in ("TMPDIR", "TEMP", "TMP"):
                run_env.setdefault(key, str(temp_root))
            run_env.setdefault("ASCEND_WORK_PATH", str(ascend_work))

        proc = subprocess.Popen(
            ["/bin/bash", "-c", script],
            cwd=str(cwd),
            env=run_env,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                out_tail, err_tail = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out_tail, err_tail = proc.communicate()
            raise subprocess.TimeoutExpired(
                exc.cmd, exc.timeout, output=out_tail, stderr=err_tail
            ) from exc
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
