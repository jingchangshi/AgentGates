# `ail-npu` Adapter (Host-First Ascend 950 PR)

Host-local engineering adapter for **Ascend Inference Lab (AIL)** using `agent_gates.device_runtime` and `agent_gates.adapter_runtime`.

## Gates

| Gate ID | Recipe | Device | Dependencies | Description |
|---|---|---|---|---|
| `ail-npu-cpu` | `ail-npu.cpu` | `none` | — | Pure CPU gate (`runners.doctor --cpu-only --json` + `pytest tests/unit tests/foundation -m "not npu and not e2e"`). Never sources CANN and never opens an NPU lease. |
| `ail-npu-build` | `ail-npu.build` | `none` | — | Reads `<source>/upstream.lock` via `tomllib`, verifies pinned repo commits (`pypto`, `simpler`, `pto_isa`, `pypto_lib`), verifies/applies tracked `patches/simpler_cann930_ccu_namespace.patch`, checks `pto_isa_build.json` + `built_runtimes` + `ptoas` wheel SHA-256 (reusing prebuilt deps or building `build_package_a5` if missing/stale), and verifies loaded versions & non-shadowing in an isolated subprocess. |
| `ail-npu-device` | `ail-npu.device` | `windowed` | `ail-npu-cpu`, `ail-npu-build` | Opens shared `device_runtime.open_device_window`, runs `runners.doctor --strict-npu --json`, verifies loaded runtime & anti-shadowing, and executes `pytest tests/foundation -m npu -v`. |
| `ail-npu-e2e` | `ail-npu.e2e` | `windowed` | `ail-npu-device` | Runs `pytest tests/e2e -v` inside monitored device window. |
| `ail-npu-megakernel` | `ail-npu.megakernel` | `windowed` | `ail-npu-device` | Runs `pytest tests/probes/test_mk0_mk1.py -v` and `python -m experiments.megakernel.run_mk1 --npu --warmup 5 --rounds 20`. |
| `ail-npu-gdn` | `ail-npu.gdn` | `windowed` | `ail-npu-device` | Prepends `pypto-lib`, runs `pytest tests/probes/test_gdn.py -v` and `python -m experiments.gdn.run_gdn --mode npu --with-conv --record-a5-gaps`. |
| `ail-npu-model` | `ail-npu.model` | `windowed` | `ail-npu-device` | Validates 64L weights, runs smoke pytest target & `experiments.p2_perf.bench_model_smoke` with `testsSkipped=0`. |
| `ail-npu-model-regression` | `ail-npu.model-regression` | `windowed` | `ail-npu-device` | Runs full P2/P2-PERF 64L device regression suite (`tests/p2/*_a5.py`) with `testsSkipped=0`. |
| `ail-npu-model-perf` | `ail-npu.model-perf` | `windowed` | `ail-npu-device` | Runs `AIL_MODEL_PERF_STEP` paired/baseline/components model benchmarks (`testsSkipped=0`). |
| `ail-npu-serving` | `ail-npu.serving` | `windowed` | `ail-npu-device` | Validates 64L weights & runs `tests/serving/test_p3_serving_real_a5.py` inside monitored device window (`testsSkipped=0`). |

## Single Source of Truth (`upstream.lock`) & Patch Management

- `scripts/ail_host_gate.py` reads `<source>/upstream.lock` directly with `tomllib`; no duplicate version tables or commit SHAs are hardcoded inside AgentGates.
- `patches/simpler_cann930_ccu_namespace.patch` is SHA-256 pinned in `manifest.json` `"files"` and verified/applied against `<AIL_NPU_DEPS_DIR>/pypto/runtime` during `ail-npu-build`.

## Anti-Shadowing Initialization Order

Every build and NPU route initializes its subprocess environment strictly in this order so `hw-native-sys/pypto` and `ptoas 0.79` take precedence over CANN's bundled `pypto` (`0.3.0`) and `ptoas` (`0.76`):

1. `export PYTHONNOUSERSITE=1`
2. `source "$AIL_NPU_CANN_SETUP"`
3. `export PATH="$VENV_BIN:$PATH"`
4. `export PYTHONPATH="$SOURCE_ROOT:$VENV_SITE:$DEPS_DIR/pypto-lib/models/qwen3_8_27b:$DEPS_DIR/pypto-lib${PYTHONPATH:+:$PYTHONPATH}"`

## Device Authorization Boundary

- Physical card selection comes solely from AgentGates (`--device-id` / workspace `allowed_npu_devices` in `config.toml`, e.g. Card 2 only for AIL P0.1).
- `env.sh` is local and git-ignored and must never set `AIL_NPU_DEVICE_ID`.
- Within the adapter subprocess, `ASCEND_RT_VISIBLE_DEVICES=<device_id>`, `AIL_LOGICAL_DEVICE_ID=0`, and `AIL_VISIBLE_DEVICES=<device_id>` are exported, and all `PYPTO_PROG_BUILD_DIR` / pytest caches / logs are kept outside `source_root`.
