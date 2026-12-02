"""Unit tests for the shared host-local adapter runtime helpers."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agent_gates import adapter_runtime


class ParseEnvFileCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_parses_plain_and_quoted_assignments(self):
        env_file = self.root / "env.sh"
        env_file.write_text(
            "# comment\n"
            "FOO_A=/opt/cann/set_env.sh\n"
            "export FOO_B='hello world'\n"
            'FOO_C=""\n',
            encoding="utf-8",
        )
        parsed = adapter_runtime.parse_env_file(env_file, ("FOO_A", "FOO_B", "FOO_C"))
        self.assertEqual(
            parsed,
            {"FOO_A": "/opt/cann/set_env.sh", "FOO_B": "hello world", "FOO_C": ""},
        )

    def test_rejects_empty_unknown_duplicate_metachar_and_symlink(self):
        empty = self.root / "empty.sh"
        empty.write_text("# only comments\n\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            adapter_runtime.parse_env_file(empty, ("FOO_A",))

        unknown = self.root / "unknown.sh"
        unknown.write_text("FOO_BAD=1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            adapter_runtime.parse_env_file(unknown, ("FOO_A",))

        dup = self.root / "dup.sh"
        dup.write_text("FOO_A=1\nFOO_A=2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            adapter_runtime.parse_env_file(dup, ("FOO_A",))

        sub = self.root / "sub.sh"
        sub.write_text("FOO_A=$(whoami)\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            adapter_runtime.parse_env_file(sub, ("FOO_A",))

        real = self.root / "real.sh"
        real.write_text("FOO_A=1\n", encoding="utf-8")
        link = self.root / "link.sh"
        link.symlink_to(real)
        with self.assertRaises(ValueError):
            adapter_runtime.parse_env_file(link, ("FOO_A",))


class SmiAndDeviceWindowCase(unittest.TestCase):
    MAP_5COL = (
        "\tNPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name\n"
        "\t0       74       0        0            Ascend950PR\n"
        "\t1       76       0        1            Ascend950PR\n"
    )
    MAP_4COL = (
        "\tNPU ID  Chip ID  Chip Phy-ID  Chip Name\n"
        "\t3       0        1            Ascend910B\n"
    )

    def test_npu_id_of_physical_supports_5col_and_4col_layouts(self):
        with patch.object(adapter_runtime, "_run_smi", return_value=self.MAP_5COL):
            self.assertEqual(adapter_runtime.npu_id_of_physical(1), 1)
        with patch.object(adapter_runtime, "_run_smi", return_value=self.MAP_4COL):
            self.assertEqual(adapter_runtime.npu_id_of_physical(1), 3)

    def test_processes_on_handles_blank_process_name(self):
        proc_out = (
            "\tNPU ID                         : 0\n"
            "\tProcess id:2330713 Process name:                  Process memory(MB):796\n"
            "\tProcess id:12345   Process name:python3           Process memory(MB):512\n"
        )

        def fake_smi(args, **_kwargs):
            return self.MAP_5COL if args == ["info", "-m"] else proc_out

        with patch.object(adapter_runtime, "_run_smi", side_effect=fake_smi):
            procs, npu_id = adapter_runtime.processes_on(0)
        self.assertEqual(npu_id, 0)
        self.assertEqual(
            procs,
            [
                {"pid": "2330713", "name": "<unknown>", "memoryMb": "796"},
                {"pid": "12345", "name": "python3", "memoryMb": "512"},
            ],
        )

    def test_check_device_ready_and_device_window_enforce_exclusivity(self):
        busy = (
            "\tNPU ID : 1\n"
            "\tProcess id:42 Process name:python3 Process memory(MB):100\n"
        )

        def fake_smi(args, **_kwargs):
            return self.MAP_5COL if args == ["info", "-m"] else busy

        with patch.object(adapter_runtime, "_run_smi", side_effect=fake_smi):
            shared = adapter_runtime.check_device_ready(1, exclusive=False)
            self.assertEqual(len(shared["processes"]), 1)
            with self.assertRaises(adapter_runtime.BlockedEnv):
                adapter_runtime.check_device_ready(1, exclusive=True)

            with tempfile.TemporaryDirectory() as td:
                lock_root = Path(td)
                idle = "\tNPU ID : 1\n\tNo process in device.\n"
                with patch.object(
                    adapter_runtime,
                    "_run_smi",
                    side_effect=lambda args, **kw: self.MAP_5COL if args == ["info", "-m"] else idle,
                ):
                    with adapter_runtime.device_window(lock_root, 1, exclusive=True) as info:
                        self.assertEqual(info["npuId"], 1)
                        with self.assertRaises(adapter_runtime.BlockedEnv):
                            with adapter_runtime.device_window(lock_root, 1, exclusive=False, wait_seconds=0.0):
                                pass

    def test_run_smi_retries_transient_exit_code_215_and_succeeds(self):
        calls = [
            subprocess.CompletedProcess(["npu-smi", "info", "-t", "proc-mem", "-i", "0"], 215, "", "busy"),
            subprocess.CompletedProcess(["npu-smi", "info", "-t", "proc-mem", "-i", "0"], 215, "", "busy"),
            subprocess.CompletedProcess(["npu-smi", "info", "-t", "proc-mem", "-i", "0"], 0, "\tNPU ID : 0\n", ""),
        ]
        with patch.object(adapter_runtime.shutil, "which", return_value="/usr/local/sbin/npu-smi"), \
                patch.object(adapter_runtime.subprocess, "run", side_effect=calls) as run_mock, \
                patch.object(adapter_runtime.time, "sleep") as sleep_mock:
            out = adapter_runtime._run_smi(["info", "-t", "proc-mem", "-i", "0"])
        self.assertEqual(out, "\tNPU ID : 0\n")
        self.assertEqual(run_mock.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep_mock.call_args_list],
            list(adapter_runtime.SMI_RETRY_BACKOFF_SECONDS),
        )

    def test_run_smi_raises_blocked_env_after_exhausting_215_retries(self):
        calls = [
            subprocess.CompletedProcess(["npu-smi", "info", "-m"], 215, "", "transient"),
            subprocess.CompletedProcess(["npu-smi", "info", "-m"], 215, "", "transient"),
            subprocess.CompletedProcess(["npu-smi", "info", "-m"], 215, "", "still failing"),
        ]
        with patch.object(adapter_runtime.shutil, "which", return_value="/usr/local/sbin/npu-smi"), \
                patch.object(adapter_runtime.subprocess, "run", side_effect=calls) as run_mock, \
                patch.object(adapter_runtime.time, "sleep"):
            with self.assertRaises(adapter_runtime.BlockedEnv) as caught:
                adapter_runtime._run_smi(["info", "-m"])
        self.assertEqual(run_mock.call_count, 3)
        self.assertIn("exited 215", str(caught.exception))

    INFO_MIXED_CARD2_IDLE = (
        "+-------------------------------------------------------------------------------------------------+\n"
        "| npu-smi 25.7.rc1                                 Version: 25.7.rc1                              |\n"
        "+--------+------------------+---------------+-----------------------------------------------------+\n"
        "| NPU ID | Name             | Health        | Power(W)    Temp(C)           Hugepages-Usage(page) |\n"
        "|        |                  | Bus-Id        | NPU Util(%) Memory-Usage(MB)  HBM-Usage(MB)         |\n"
        "+========+==================+===============+=====================================================+\n"
        "| 0      | Ascend950PR      | Alarm         | 313.6       72                0     / 0             |\n"
        "|        |                  | 0000:0E:00.0  | 0           0    / 0          7584  / 131072        |\n"
        "+========+==================+===============+=====================================================+\n"
        "| 1      | Ascend950PR      | Alarm         | 198.2       68                0     / 0             |\n"
        "|        |                  | 0000:55:00.0  | 0           0    / 0          6953  / 131072        |\n"
        "+========+==================+===============+=====================================================+\n"
        "| 2      | Ascend950PR      | OK            | 200.2       59                0     / 0             |\n"
        "|        |                  | 0000:8B:00.0  | 0           0    / 0          5426  / 131072        |\n"
        "+========+==================+===============+=====================================================+\n"
        "+---------------------------+---------------+-----------------------------------------------------+\n"
        "| NPU ID                    | Process id    | Process name             | Process memory(MB)       |\n"
        "+===========================+===============+=====================================================+\n"
        "| 0                         | 2837347       | pytest                   | 278                     |\n"
        "| 0                         | 2465067       | python3                  | 523                     |\n"
        "+===========================+===============+=====================================================+\n"
        "| 1                         | 2498715       | python                   | 750                     |\n"
        "+===========================+===============+=====================================================+\n"
        "| No running processes found in NPU 2                                                             |\n"
        "+===========================+===============+=====================================================+\n"
    )
    MAP_3CARDS = (
        "\tNPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name\n"
        "\t0       74       0        0            Ascend950PR\n"
        "\t1       76       0        1            Ascend950PR\n"
        "\t2       84       0        2            Ascend950PR\n"
    )

    def test_processes_on_falls_back_to_npu_smi_info_when_proc_mem_207_and_card2_idle(self):
        seen_calls: list[tuple[list[str], dict | None]] = []

        def fake_subproc(cmd, **kwargs):
            args = cmd[1:]
            seen_calls.append((args, kwargs.get("env")))
            if args == ["info", "-m"]:
                return subprocess.CompletedProcess(cmd, 0, self.MAP_3CARDS, "")
            if args == ["info", "-t", "proc-mem", "-i", "2"]:
                return subprocess.CompletedProcess(
                    cmd,
                    207,
                    '\tNPU ID                         : 2\nFailed to query npu chip: 0 info.\n\nFailed to query "proc-mem" info.\n',
                    "",
                )
            if args == ["info"]:
                return subprocess.CompletedProcess(cmd, 0, self.INFO_MIXED_CARD2_IDLE, "")
            raise AssertionError(f"unexpected smi args: {args}")

        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "2"}, clear=False), \
                patch.object(adapter_runtime.shutil, "which", return_value="/usr/local/sbin/npu-smi"), \
                patch.object(adapter_runtime.subprocess, "run", side_effect=fake_subproc):
            procs, npu_id = adapter_runtime.processes_on(2)

        self.assertEqual(npu_id, 2)
        self.assertEqual(procs, [])
        self.assertEqual([args for args, _ in seen_calls], [
            ["info", "-m"],
            ["info", "-t", "proc-mem", "-i", "2"],
            ["info"],
        ])
        info_env = seen_calls[2][1]
        self.assertIsNotNone(info_env)
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", info_env)

    def test_processes_on_fallback_extracts_only_target_npu_rows(self):
        info_busy = self.INFO_MIXED_CARD2_IDLE.replace(
            "| No running processes found in NPU 2                                                             |",
            "| 2                         | 55555       | python3                  | 1024                    |\n"
            "| 2                         | 55556       |                          | 512                     |",
        )

        def fake_smi(args, **_kwargs):
            if args == ["info", "-m"]:
                return self.MAP_3CARDS
            if args == ["info", "-t", "proc-mem", "-i", "2"]:
                raise adapter_runtime.BlockedEnv(
                    'npu-smi info -t proc-mem -i 2 exited 207: Failed to query "proc-mem" info.'
                )
            if args == ["info"]:
                return info_busy
            raise AssertionError(f"unexpected smi args: {args}")

        with patch.object(adapter_runtime, "_run_smi", side_effect=fake_smi):
            procs, npu_id = adapter_runtime.processes_on(2)

        self.assertEqual(npu_id, 2)
        self.assertEqual(
            procs,
            [
                {"pid": "55555", "name": "python3", "memoryMb": "1024"},
                {"pid": "55556", "name": "<unknown>", "memoryMb": "512"},
            ],
        )

    def test_processes_on_fallback_fails_closed_on_missing_npu_or_non_unsupported_error(self):
        # 1. Generic proc-mem failure (exit 1) must NOT fall back to `npu-smi info`.
        calls_generic: list[list[str]] = []

        def fake_generic(args, **_kwargs):
            calls_generic.append(args)
            if args == ["info", "-m"]:
                return self.MAP_3CARDS
            raise adapter_runtime.BlockedEnv("npu-smi info -t proc-mem -i 2 exited 1: smi failure")

        with patch.object(adapter_runtime, "_run_smi", side_effect=fake_generic):
            with self.assertRaises(adapter_runtime.BlockedEnv):
                adapter_runtime.processes_on(2)
        self.assertEqual(calls_generic, [["info", "-m"], ["info", "-t", "proc-mem", "-i", "2"]])

        # 2. Fallback `npu-smi info` fails -> BlockedEnv
        def fake_info_fail(args, **_kwargs):
            if args == ["info", "-m"]:
                return self.MAP_3CARDS
            if args == ["info", "-t", "proc-mem", "-i", "2"]:
                raise adapter_runtime.BlockedEnv(
                    'npu-smi info -t proc-mem -i 2 exited 207: Failed to query "proc-mem" info.'
                )
            raise adapter_runtime.BlockedEnv("npu-smi info exited 1: driver down")

        with patch.object(adapter_runtime, "_run_smi", side_effect=fake_info_fail):
            with self.assertRaises(adapter_runtime.BlockedEnv) as caught_fail:
                adapter_runtime.processes_on(2)
        self.assertIn("driver down", str(caught_fail.exception))

        # 3. Fallback `npu-smi info` omits NPU 2 -> BlockedEnv
        omitted_info = (
            "| NPU ID | Name | Health | Power(W) |\n"
            "| 0 | Ascend950PR | Alarm | 313.6 |\n"
            "| 1 | Ascend950PR | Alarm | 198.2 |\n"
            "| NPU ID | Process id | Process name | Process memory(MB) |\n"
            "| 0 | 2837347 | pytest | 278 |\n"
            "| 1 | 2498715 | python | 750 |\n"
        )
        with patch.object(
            adapter_runtime,
            "_run_smi",
            side_effect=lambda args, **kw: (
                self.MAP_3CARDS
                if args == ["info", "-m"]
                else (
                    (_ for _ in ()).throw(
                        adapter_runtime.BlockedEnv('npu-smi info -t proc-mem -i 2 exited 207: Failed to query "proc-mem" info.')
                    )
                    if args == ["info", "-t", "proc-mem", "-i", "2"]
                    else omitted_info
                )
            ),
        ):
            with self.assertRaises(adapter_runtime.BlockedEnv) as caught_omit:
                adapter_runtime.processes_on(2)
        self.assertIn("did not report NPU ID 2", str(caught_omit.exception))

        # 4. Fallback `npu-smi info` has no process table -> BlockedEnv
        no_table_info = (
            "| NPU ID | Name | Health | Power(W) |\n"
            "| 2 | Ascend950PR | OK | 200.2 |\n"
        )
        with patch.object(
            adapter_runtime,
            "_run_smi",
            side_effect=lambda args, **kw: (
                self.MAP_3CARDS
                if args == ["info", "-m"]
                else (
                    (_ for _ in ()).throw(
                        adapter_runtime.BlockedEnv('npu-smi info -t proc-mem -i 2 exited 207: Failed to query "proc-mem" info.')
                    )
                    if args == ["info", "-t", "proc-mem", "-i", "2"]
                    else no_table_info
                )
            ),
        ):
            with self.assertRaises(adapter_runtime.BlockedEnv) as caught_notbl:
                adapter_runtime.processes_on(2)
        self.assertIn("no process table", str(caught_notbl.exception))


class RunHostBashCase(unittest.TestCase):
    def test_set_plus_u_cann_and_temp_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cann = root / "set_env.sh"
            # Intentionally references an unbound variable under set -u.
            cann.write_text('export TEST_CANN="${UNBOUND_VAR:-ok}"\nTEST_PROBE=$UNBOUND_2\n', encoding="utf-8")
            done = adapter_runtime.run_host_bash(
                'echo "CANN=$TEST_CANN WORK=$ASCEND_WORK_PATH"',
                cwd=root,
                cann_setup=cann,
                isolate_temp=True,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("CANN=ok WORK=", done.stdout)
            work_path = done.stdout.strip().split("WORK=")[1]
            self.assertFalse(Path(work_path).exists())

    def test_timeout_kills_process_group(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(subprocess.TimeoutExpired):
                adapter_runtime.run_host_bash(
                    "sleep 10 & wait",
                    cwd=Path(td),
                    timeout=0.2,
                    isolate_temp=True,
                )


if __name__ == "__main__":
    unittest.main()
