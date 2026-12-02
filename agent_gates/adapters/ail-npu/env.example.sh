# Machine configuration template for the host-local AIL Ascend NPU Adapter.
#
# Copy to `env.sh` beside this template (git-ignored) and fill in host-specific paths:
#
#     cd <repo-root>/agent_gates/adapters/ail-npu
#     cp env.example.sh env.sh
#     chmod 600 env.sh
#
# Lookup order:
#   1. $AIL_NPU_ENV_FILE (explicit absolute path; must exist)
#   2. agent_gates/adapters/ail-npu/env.sh beside this template
#
# Format & strictness rules:
#   * Plain `NAME=VALUE` data lines only (no `export `, no `$()` or backtick
#     expansion, no duplicate keys, no comments after values).
#   * Conflicting `AIL_NPU_*` exports in the calling shell are refused by name
#     so stale shell state cannot mask this file.
#
# Launch-only parameters (NEVER write these in env.sh):
#   * AIL_NPU_DEVICE_ID: passed per run via `--device-id` or local config.toml.
#   * AIL_NPU_REQUIRE_EXCLUSIVE_DEVICE: forwarded by AgentGates devices config.

# Required: absolute path to the isolated AIL virtualenv Python >= 3.12 binary
# (e.g. <workspace>/.ail_venv/bin/python).
AIL_NPU_PYTHON=

# Required for build and NPU gates (leave empty for pure CPU-only hosts):
# absolute path to CANN `set_env.sh` (e.g. <cann-root>/cann-9.3.0/set_env.sh).
# NEVER sourced by `ail-npu-cpu`.
AIL_NPU_CANN_SETUP=

# Required for build and NPU gates: absolute path to the directory holding
# pre-cloned/built `pypto`, `pypto/runtime` (simpler), `pypto-lib`, and
# `ptoas-0.79-*.whl` (e.g. <workspace>/.ail_deps).
AIL_NPU_DEPS_DIR=

# Required for build and NPU gates: absolute path to the directory containing
# `ptoas` v0.79 (`bin/ptoas` or `ptoas`, e.g. <workspace>/.ail_venv).
AIL_NPU_PTOAS_ROOT=

# Relative subdirectory name under `--source` used by AgentGates for its
# `build:<dir>` resource lease (comment out or keep `build`; never set empty).
AIL_NPU_BUILD_SUBDIR=build

# Optional: absolute directory OUTSIDE `--source` where gate logs, pytest caches,
# `PYPTO_PROG_BUILD_DIR`, and `AIL_EVIDENCE_DIR` artifacts are written.
AIL_NPU_EVIDENCE_DIR=
