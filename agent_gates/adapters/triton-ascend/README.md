# `triton-ascend` Adapter

Host-local, source-immutable (`sourceWrite: false`) AgentGates adapter for `triton-ascend`.

## Gates

| Gate | Recipe | Device | Purpose |
| --- | --- | --- | --- |
| `triton-ascend-build` | `triton-ascend.build` | none | Incrementally stage `--source` into `TRITON_ASCEND_WORK_ROOT/stage`, compile `triton_ascend` offline against `TRITON_ASCEND_LLVM_SYSPATH` and `TRITON_ASCEND_ASCENDNPU_IR_SRC` (`<= 16` Ninja jobs), install the wheel into isolated `TRITON_ASCEND_WORK_ROOT/site-packages`, and verify `libtriton.so`, `triton-opt`, `triton.language.extra.tla`, and `tla_builder`. |
| `triton-ascend-cpu` | `triton-ascend.cpu` | none | Run CPU/IR `pytest` (`TLA_TEST_STAGE=ir`, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`) against the isolated build (`TRITON_ASCEND_CPU_TESTS`, defaulting to `third_party/ascend/unittest/tla_ut/test_jit.py` and `test_range.py`). |
| `triton-ascend-device` | `triton-ascend.device` | `npu:<id>` (`deviceWindow: 60s`) | Acquire `npu:<id>` lease, record `npu-smi` occupancy, source CANN + Conda, run built-in `triton` + `tla` + NPU compute probe, and execute optional `TRITON_ASCEND_DEVICE_TESTS` (`TLA_TEST_STAGE=run`), after `triton-ascend-cpu`. |

## Machine Configuration

Copy `env.example.sh` to `env.sh` (git-ignored) and populate host paths.
Never write `TRITON_ASCEND_DEVICE_ID` or `TRITON_ASCEND_REQUIRE_EXCLUSIVE_DEVICE` in `env.sh`.
