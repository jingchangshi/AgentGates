# Machine configuration template for the host-local triton-ascend Adapter.
#
# Copy to `env.sh` beside this template (git-ignored) and fill in host paths:
#
#     cd <repo-root>/agent_gates/adapters/triton-ascend
#     cp env.example.sh env.sh
#     chmod 600 env.sh
#
# Lookup order:
#   1. $TRITON_ASCEND_ENV_FILE (explicit absolute path; must exist)
#   2. agent_gates/adapters/triton-ascend/env.sh beside this template
#
# Strict data rules:
#   * Plain `NAME=VALUE` lines only (no shell expansion or command substitution).
#   * Conflicting `TRITON_ASCEND_*` exports in the calling shell are refused.
#
# Launch-only parameters (NEVER write these in env.sh):
#   * TRITON_ASCEND_DEVICE_ID: passed per run via `--device-id` or config.toml.
#   * TRITON_ASCEND_REQUIRE_EXCLUSIVE_DEVICE: forwarded by AgentGates devices config.

# ---------------------------------------------------------------------------
# Toolchain — host-local CANN, Conda, LLVM, AscendNPU-IR, & BiShengIR
# ---------------------------------------------------------------------------
# Required: absolute host path to CANN `set_env.sh`.
TRITON_ASCEND_CANN_SETUP=

# Required: absolute host path to Conda shell hook (`conda.sh`).
TRITON_ASCEND_CONDA_SH=

# Required: Conda environment name.
TRITON_ASCEND_CONDA_ENV=

# Optional: absolute host path to custom Conda envs directory.
TRITON_ASCEND_CONDA_ENVS_PATH=

# Optional: explicit absolute path to python3 inside TRITON_ASCEND_CONDA_ENV.
TRITON_ASCEND_PYTHON=

# Required for `--build`: absolute host path to prebuilt patched LLVM install dir
# (must contain `include/`, `lib/`, and `bin/FileCheck`).
TRITON_ASCEND_LLVM_SYSPATH=

# Optional: absolute host path to an external AscendNPU-IR checkout used as
# `-DASCENDNPU_IR_SRC_DIR=...` when `third_party/ascend/AscendNPU-IR` is not populated.
TRITON_ASCEND_ASCENDNPU_IR_SRC=

# Optional: directory containing `bishengir-compile` / `bishengir-opt`.
TRITON_ASCEND_BISHENGIR_BIN=

# Required: isolated host work root OUTSIDE `--source`.
# Stores incremental staging tree (`stage/`), build dir, wheels, isolated `site-packages/`,
# build logs, and stamp.
TRITON_ASCEND_WORK_ROOT=

# Optional: explicit absolute path to `cmake` (>=3.20,<4.0 recommended).
TRITON_ASCEND_CMAKE_BIN=

# ---------------------------------------------------------------------------
# Build / lease settings
# ---------------------------------------------------------------------------
# Single relative directory name under `WORK_ROOT` / `build:<dir>` lease.
TRITON_ASCEND_BUILD_SUBDIR=build

# Build parallelism, strictly capped at <= 16 cores.
TRITON_ASCEND_NINJA_JOBS=16

# Concurrent link jobs (`TRITON_PARALLEL_LINK_JOBS`, 1..4).
TRITON_ASCEND_LINK_JOBS=2

# Optional: `ON` or `OFF` for `-DTRITON_BUILD_UT` (default `OFF`).
TRITON_ASCEND_BUILD_UT=OFF

# ---------------------------------------------------------------------------
# Test selection — CPU/IR and NPU device tests
# ---------------------------------------------------------------------------
# Optional: comma/whitespace-separated RELATIVE paths inside `--source` for CPU pytest.
# Leave empty to run:
#   third_party/ascend/unittest/tla_ut/test_jit.py,third_party/ascend/unittest/tla_ut/test_range.py
TRITON_ASCEND_CPU_TESTS=

# Optional: comma/whitespace-separated RELATIVE paths inside `--source` for extra
# device tests executed inside the `npu:<id>` lease window after the built-in probe.
TRITON_ASCEND_DEVICE_TESTS=

# Optional: `auto` (default), `script`, or `pytest`.
TRITON_ASCEND_DEVICE_TEST_MODE=auto
