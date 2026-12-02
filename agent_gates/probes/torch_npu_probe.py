#!/usr/bin/env python3
"""Standalone L1 active NPU device probe (torch-npu or optional pypto).

Runs inside an isolated subprocess under an already-acquired device lease with
``ASCEND_RT_VISIBLE_DEVICES`` pinned to a single physical card after CANN/Conda
initialization. Zero AIL/TileFoundry imports; zero CPU fallback on failure.

Exit codes:
  0  Probe passed all checks and numerical verification against CPU Golden.
  2  Device/runtime unavailable or kernel execution/isolation error.
  3  Probe environment/import error (missing torch, torch_npu, or pypto).
  4  Numerical mismatch against independent CPU Golden reference.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

EXIT_OK = 0
EXIT_DEVICE_FAIL = 2
EXIT_ENV_ERROR = 3
EXIT_NUMERICAL_FAIL = 4

FP32_ATOL = 1e-5
FP32_RTOL = 1e-5
BF16_GEMM_ATOL = 1.0
BF16_GEMM_RTOL = 5e-2


def _detect_cann_version() -> str | None:
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH"):
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        base = Path(raw)
        for candidate in (
            base / "version.cfg",
            base / "version.info",
            base / "runtime" / "version.info",
            base / "compiler" / "version.info",
        ):
            if candidate.is_file():
                try:
                    for line in candidate.read_text(encoding="utf-8", errors="replace").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#"):
                            if "=" in line:
                                _, val = line.split("=", 1)
                                val = val.strip().strip('"').strip("'")
                                if val:
                                    return val
                            return line
                except OSError:
                    pass
        if base.name:
            return base.name
    return None


def _max_abs_and_rel(actual, reference) -> tuple[float, float]:
    diff = (actual - reference).abs()
    max_abs = float(diff.max().item())
    denom = reference.abs()
    mask = denom > 0
    if not bool(mask.any()):
        return max_abs, 0.0
    rel = diff[mask] / denom[mask]
    return max_abs, float(rel.max().item())


def _base_report(*, probe_type: str, physical_id: str | None, bf16_gemm: bool) -> dict:
    return {
        "probeType": probe_type,
        "physicalDeviceId": physical_id,
        "logicalDeviceId": 0,
        "visibleDevices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "cannVersion": _detect_cann_version(),
        "pythonVersion": sys.version.split()[0],
        "pythonExecutable": sys.executable,
        "torchVersion": None,
        "torchNpuVersion": None,
        "compute": {
            "npuAvailable": False,
            "deviceCount": 0,
            "tensorOnDevice": False,
            "vectorOk": False,
            "bf16GemmEnabled": bool(bf16_gemm),
            "bf16GemmOk": None if not bf16_gemm else False,
            "synchronizeOk": False,
            "deviceMemoryAllocated": 0,
            "numericalOk": False,
            "fp32MaxAbsError": None,
            "fp32MaxRelError": None,
            "bf16GemmMaxAbsError": None,
            "bf16GemmMaxRelError": None,
        },
        "failureClassification": None,
        "error": None,
        "elapsedSeconds": 0.0,
    }


def _run_torch_npu(report: dict, *, elements: int, bf16_gemm: bool) -> int:
    compute = report["compute"]
    try:
        import torch
    except BaseException as exc:
        report["failureClassification"] = "probe_env_error"
        report["error"] = f"cannot import torch: {type(exc).__name__}: {exc}"
        return EXIT_ENV_ERROR
    report["torchVersion"] = getattr(torch, "__version__", None)

    try:
        import torch_npu
    except BaseException as exc:
        report["failureClassification"] = "probe_env_error"
        report["error"] = f"cannot import torch_npu: {type(exc).__name__}: {exc}"
        return EXIT_ENV_ERROR
    report["torchNpuVersion"] = getattr(torch_npu, "__version__", None)

    try:
        available = bool(torch.npu.is_available())
        count = int(torch.npu.device_count()) if available else 0
    except BaseException as exc:
        report["failureClassification"] = "device_unavailable"
        report["error"] = f"probing torch.npu failed: {type(exc).__name__}: {exc}"
        return EXIT_DEVICE_FAIL

    compute["npuAvailable"] = available
    compute["deviceCount"] = count
    if not available:
        report["failureClassification"] = "device_unavailable"
        report["error"] = "torch.npu.is_available() returned False"
        return EXIT_DEVICE_FAIL
    if count == 0:
        report["failureClassification"] = "device_unavailable"
        report["error"] = "torch.npu.device_count() returned 0"
        return EXIT_DEVICE_FAIL
    if count != 1:
        report["failureClassification"] = "probe_env_error"
        report["error"] = (
            f"expected torch.npu.device_count() == 1 under ASCEND_RT_VISIBLE_DEVICES="
            f"{report['visibleDevices']!r}, got {count}"
        )
        return EXIT_DEVICE_FAIL

    try:
        torch.npu.set_device(0)
        with torch.no_grad():
            torch.manual_seed(0)
            a_cpu = torch.linspace(-2.0, 2.0, elements, dtype=torch.float32)
            b_cpu = torch.linspace(1.0, 3.0, elements, dtype=torch.float32)
            a_npu = a_cpu.to("npu:0")
            b_npu = b_cpu.to("npu:0")
            on_dev = (
                getattr(getattr(a_npu, "device", None), "type", None) == "npu"
                and getattr(getattr(b_npu, "device", None), "type", None) == "npu"
            )
            compute["tensorOnDevice"] = bool(on_dev)
            if not on_dev:
                report["failureClassification"] = "device_error"
                report["error"] = "allocated tensors did not reside on npu device"
                return EXIT_DEVICE_FAIL

            c_npu = (a_npu + b_npu) * 2.0
            torch.npu.synchronize()
            c_host = c_npu.cpu()
            expected = (a_cpu + b_cpu) * 2.0
            fp32_abs, fp32_rel = _max_abs_and_rel(c_host, expected)
            compute["fp32MaxAbsError"] = fp32_abs
            compute["fp32MaxRelError"] = fp32_rel
            vector_ok = bool(torch.allclose(c_host, expected, atol=FP32_ATOL, rtol=FP32_RTOL))
            compute["vectorOk"] = vector_ok

            bf16_ok = True
            if bf16_gemm:
                m1_cpu = torch.randn((64, 64), dtype=torch.bfloat16)
                m2_cpu = torch.randn((64, 64), dtype=torch.bfloat16)
                out_npu = torch.matmul(m1_cpu.to("npu:0"), m2_cpu.to("npu:0"))
                torch.npu.synchronize()
                out_host = out_npu.cpu().float()
                ref = torch.matmul(m1_cpu.float(), m2_cpu.float())
                gemm_abs, gemm_rel = _max_abs_and_rel(out_host, ref)
                compute["bf16GemmMaxAbsError"] = gemm_abs
                compute["bf16GemmMaxRelError"] = gemm_rel
                bf16_ok = bool(
                    torch.allclose(out_host, ref, atol=BF16_GEMM_ATOL, rtol=BF16_GEMM_RTOL)
                )
                compute["bf16GemmOk"] = bf16_ok

            compute["synchronizeOk"] = True
            mem_alloc = int(torch.npu.max_memory_allocated(0))
            compute["deviceMemoryAllocated"] = mem_alloc
            compute["numericalOk"] = bool(vector_ok and bf16_ok)

            if not compute["numericalOk"]:
                report["failureClassification"] = "device_error"
                report["error"] = (
                    f"active probe numerical verification failed "
                    f"(vectorOk={vector_ok}, bf16GemmOk={compute['bf16GemmOk']}, "
                    f"fp32MaxAbs={fp32_abs}, bf16MaxAbs={compute['bf16GemmMaxAbsError']})"
                )
                return EXIT_NUMERICAL_FAIL
            if mem_alloc <= 0:
                report["failureClassification"] = "device_error"
                report["error"] = f"torch.npu.max_memory_allocated(0) returned {mem_alloc} <= 0"
                return EXIT_DEVICE_FAIL
    except BaseException as exc:
        traceback.print_exc(file=sys.stderr)
        report["failureClassification"] = "device_error"
        report["error"] = f"NPU compute failed: {type(exc).__name__}: {exc}"
        return EXIT_DEVICE_FAIL

    return EXIT_OK


def _run_pypto(report: dict, *, physical_id: str | None, bf16_gemm: bool) -> int:
    compute = report["compute"]
    try:
        import torch
        report["torchVersion"] = getattr(torch, "__version__", None)
    except BaseException:
        pass
    try:
        import pypto
    except BaseException as exc:
        report["failureClassification"] = "probe_env_error"
        report["error"] = f"cannot import pypto: {type(exc).__name__}: {exc}"
        return EXIT_ENV_ERROR

    hook_mod_name = os.environ.get("AGENT_GATES_PYPTO_PROBE_MODULE", "").strip()
    probe_fn = None
    if hook_mod_name:
        try:
            hook_mod = importlib.import_module(hook_mod_name)
            probe_fn = getattr(hook_mod, "run_probe", None)
        except BaseException as exc:
            report["failureClassification"] = "probe_env_error"
            report["error"] = f"cannot load pypto probe module {hook_mod_name!r}: {exc}"
            return EXIT_ENV_ERROR
    if probe_fn is None:
        probe_fn = getattr(pypto, "run_vector_add_probe", None)

    if callable(probe_fn):
        try:
            res = probe_fn(
                logical_device_id=0,
                physical_device_id=physical_id,
                bf16_gemm=bf16_gemm,
            )
            if isinstance(res, dict):
                compute.update(res.get("compute", res))
                if not compute.get("npuAvailable") or not compute.get("numericalOk"):
                    report["failureClassification"] = res.get(
                        "failureClassification", "device_error"
                    )
                    report["error"] = res.get("error", "pypto device probe failed")
                    return EXIT_DEVICE_FAIL
                return EXIT_OK
        except BaseException as exc:
            traceback.print_exc(file=sys.stderr)
            report["failureClassification"] = "device_error"
            report["error"] = f"pypto probe execution failed: {type(exc).__name__}: {exc}"
            return EXIT_DEVICE_FAIL

    report["failureClassification"] = "probe_env_error"
    report["error"] = (
        "pypto probe type requested, but neither pypto.run_vector_add_probe "
        "nor AGENT_GATES_PYPTO_PROBE_MODULE is available"
    )
    return EXIT_ENV_ERROR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AgentGates standalone L1 active NPU probe")
    parser.add_argument("--probe-type", choices=("torch-npu", "pypto"), default="torch-npu")
    parser.add_argument("--physical-device-id", default=None)
    parser.add_argument("--bf16-gemm", action="store_true")
    parser.add_argument("--elements", type=int, default=1024)
    args = parser.parse_args(argv)

    started = time.monotonic()
    report = _base_report(
        probe_type=args.probe_type,
        physical_id=args.physical_device_id,
        bf16_gemm=bool(args.bf16_gemm),
    )
    if args.probe_type == "pypto":
        rc = _run_pypto(report, physical_id=args.physical_device_id, bf16_gemm=bool(args.bf16_gemm))
    else:
        rc = _run_torch_npu(report, elements=max(16, int(args.elements)), bf16_gemm=bool(args.bf16_gemm))
    report["elapsedSeconds"] = round(time.monotonic() - started, 3)
    print(json.dumps(report, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
