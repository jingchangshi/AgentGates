#!/usr/bin/env bash
# From-scratch one-click end-to-end verification script for GLM 5.2
# (default: 2-card TP=2, 4 layers, 8 tokens, random weights, --scope boundaries).
#
# Complies strictly with AGENTS.md:
#   - TD build (triton_dist + cann_shmem + 4 AscendC .c310.bc) runs ONLY via
#     AgentGates (`megakernel-npu-build`) with receipt verification.
#   - BlockRT reference Dump build, AscendC host tiling build, preflight, and
#     GLM 5.2 Golden vs TD accuracy run use `scripts/glm52_single_card.py`.
#   - Never auto-selects NPU cards; `--device-id` must be explicitly passed.
#
# Usage:
#   bash run_glm52_2card_4layer_e2e.sh --device-id 0
#   bash run_glm52_2card_4layer_e2e.sh --device-id 0 --layers 4 --tp-size 2 --tokens 8 --scope boundaries --seed 0
#   bash run_glm52_2card_4layer_e2e.sh --device-id 0 --skip-build

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ADAPTER_DIR}/../../.." && pwd)"
AG_BIN="${AGENT_GATES_BIN:-${REPO_ROOT}/.venv/bin/agent-gates}"
EVIDENCE_ROOT="${HOME}/.local/state/agent-gates/v2/evidence"

DEVICE_ID=""
LAYERS="4"
TP_SIZE="2"
TOKENS="8"
SCOPE="boundaries"
SEED="0"
MODEL_PATH=""
SKIP_BUILD=0

usage() {
  cat <<'EOF'
Usage: run_glm52_2card_4layer_e2e.sh --device-id <BASE_CARD_ID> [options]

Required:
  --device-id <ID>      Authorized base NPU card ID (uses ID .. ID+TP_SIZE-1)

Options:
  --layers <N>          Number of GLM 5.2 layers (default: 4)
  --tp-size <N>         Tensor-parallel card count (default: 2)
  --tokens <N>          Prefill token count (default: 8)
  --scope <SCOPE>       Comparison scope: boundaries | final (default: boundaries)
  --seed <N>            Random weight seed (default: 0)
  --model-path <PATH>   Optional real checkpoint directory (default: random weights)
  --skip-build          Skip reference/TD/tiling builds and run preflight + E2E only
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device-id)  DEVICE_ID="${2:?missing value for --device-id}"; shift 2 ;;
    --layers)     LAYERS="${2:?missing value for --layers}"; shift 2 ;;
    --tp-size)    TP_SIZE="${2:?missing value for --tp-size}"; shift 2 ;;
    --tokens)     TOKENS="${2:?missing value for --tokens}"; shift 2 ;;
    --scope)      SCOPE="${2:?missing value for --scope}"; shift 2 ;;
    --seed)       SEED="${2:?missing value for --seed}"; shift 2 ;;
    --model-path) MODEL_PATH="${2:?missing value for --model-path}"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "[ERROR] Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${DEVICE_ID}" ]]; then
  echo "[ERROR] --device-id is required (never auto-select NPU cards)." >&2
  usage
  exit 2
fi

read_env_value() {
  local file="$1"
  local key="$2"
  python3 - "$file" "$key" <<'PY'
import sys
path, target = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as fh:
    for raw in fh:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == target:
            print(v.strip())
            sys.exit(0)
sys.exit(1)
PY
}

ENV_SH="${ADAPTER_DIR}/env.sh"
GLM52_ENV="${ADAPTER_DIR}/glm52.env"

for f in "${AG_BIN}" "${ENV_SH}" "${GLM52_ENV}"; do
  if [[ ! -e "${f}" ]]; then
    echo "[ERROR] Missing required file: ${f}" >&2
    exit 1
  fi
done

TD_SOURCE="$(read_env_value "${GLM52_ENV}" "GLM52_TD_SOURCE")"
REF_HOME="$(read_env_value "${GLM52_ENV}" "GLM52_REFERENCE_HOME")"
ENABLE_ASCENDC="$(read_env_value "${ENV_SH}" "MEGAKERNEL_NPU_ENABLE_ASCENDC_OPS" || true)"
BUILD_SHMEM="$(read_env_value "${ENV_SH}" "MEGAKERNEL_NPU_BUILD_SHMEM" || true)"

echo "================================================================"
echo " GLM 5.2 Multi-Card E2E Verification"
echo "   TD Source   : ${TD_SOURCE}"
echo "   Ref Home    : ${REF_HOME}"
echo "   Shape       : layers=${LAYERS} tp=${TP_SIZE} tokens=${TOKENS} scope=${SCOPE} seed=${SEED}"
echo "   Device Base : npu:${DEVICE_ID} (cards ${DEVICE_ID}..$((DEVICE_ID + TP_SIZE - 1)))"
echo "   Skip Build  : ${SKIP_BUILD}"
echo "================================================================"

if [[ "${ENABLE_ASCENDC}" != "ON" ]]; then
  echo "[ERROR] ${ENV_SH} must set MEGAKERNEL_NPU_ENABLE_ASCENDC_OPS=ON" >&2
  exit 1
fi
if [[ "${TP_SIZE}" -gt 1 && "${BUILD_SHMEM}" != "ON" ]]; then
  echo "[ERROR] TP=${TP_SIZE} requires MEGAKERNEL_NPU_BUILD_SHMEM=ON in ${ENV_SH}" >&2
  exit 1
fi

# Step 1: Prepare isolated BlockRT reference checkout if absent
cd "${ADAPTER_DIR}"
if [[ ! -d "${REF_HOME}" ]]; then
  echo "[STEP 1/6] Preparing isolated BlockRT reference checkout..."
  python3 scripts/glm52_single_card.py prepare
else
  echo "[STEP 1/6] BlockRT reference checkout already exists at ${REF_HOME}"
fi

# Step 2: Ensure untracked 3rdparty symlinks in TD checkout exist
echo "[STEP 2/6] Checking untracked 3rdparty symlinks in ${TD_SOURCE}..."
ensure_symlink() {
  local link_path="$1"
  local target_path="$2"
  if [[ ! -e "${target_path}" ]]; then
    echo "[ERROR] Missing reference target for symlink: ${target_path}" >&2
    exit 1
  fi
  if [[ -L "${link_path}" ]]; then
    local cur
    cur="$(readlink -f "${link_path}")"
    if [[ "${cur}" != "$(readlink -f "${target_path}")" ]]; then
      echo "[ERROR] Symlink ${link_path} points to ${cur}, expected ${target_path}" >&2
      exit 1
    fi
  elif [[ -e "${link_path}" ]]; then
    echo "[ERROR] Path exists and is not a symlink: ${link_path}" >&2
    exit 1
  else
    ln -s "${target_path}" "${link_path}"
    echo "  Created symlink: ${link_path} -> ${target_path}"
  fi
}

ensure_symlink "${TD_SOURCE}/3rdparty/ascendc-ops" "${REF_HOME}/examples/operators"
ensure_symlink "${TD_SOURCE}/3rdparty/catlass"     "${REF_HOME}/3rdparty/catlass"
ensure_symlink "${TD_SOURCE}/3rdparty/catlass_a5"  "${REF_HOME}/3rdparty/catlass_a5"

# Step 3: AgentGates environment doctor check
echo "[STEP 3/6] Running AgentGates doctor..."
"${AG_BIN}" doctor --adapter megakernel-npu --source "${TD_SOURCE}" --json

# Step 4: Build reference Dump runtime + TD (via AgentGates) + AscendC host tiling
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "[STEP 4a/6] Building BlockRT reference Dump runtime..."
  python3 scripts/glm52_single_card.py build-reference

  echo "[STEP 4b/6] Submitting AgentGates megakernel-npu-build (triton_dist + cann_shmem + 4 c310.bc)..."
  EXEC_ID="$("${AG_BIN}" submit --workspace megakernel --adapter megakernel-npu \
    --gate megakernel-npu-build --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["execution_id"])')"
  echo "  execution_id=${EXEC_ID}"

  RUN_ID=""
  for _ in $(seq 1 80); do
    WAIT_JSON="$("${AG_BIN}" wait --execution-id "${EXEC_ID}" --timeout 3700 --json)"
    TIMED_OUT="$(echo "${WAIT_JSON}" | python3 -c 'import json,sys; print(1 if json.load(sys.stdin).get("timed_out") else 0)')"
    if [[ "${TIMED_OUT}" -eq 0 ]]; then
      RUN_ID="$(echo "${WAIT_JSON}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"].get("run_id") or "")')"
      STATE="$(echo "${WAIT_JSON}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"].get("state") or "")')"
      echo "  build worker finished: state=${STATE} run_id=${RUN_ID}"
      break
    fi
  done

  if [[ -z "${RUN_ID}" ]]; then
    echo "[ERROR] megakernel-npu-build did not produce a run_id" >&2
    exit 1
  fi

  echo "[STEP 4c/6] Verifying AgentGates build receipt (${RUN_ID})..."
  "${AG_BIN}" report --run-id "${RUN_ID}" --evidence-root "${EVIDENCE_ROOT}" --json | \
    python3 -c 'import json,sys; d=json.load(sys.stdin); print("  report status:", d["status"]); sys.exit(0 if d["status"]=="PASS" else 1)'
  "${AG_BIN}" verify-requirements --workspace megakernel --adapter megakernel-npu \
    --gate megakernel-npu-build --run-id "${RUN_ID}" --json | \
    python3 -c 'import json,sys; d=json.load(sys.stdin); print("  verify-requirements satisfied:", d["satisfied"]); sys.exit(0 if d["satisfied"] else 1)'

  echo "[STEP 4d/6] Building AscendC host tiling extension..."
  python3 scripts/glm52_single_card.py build-tiling
else
  echo "[STEP 4/6] Skipping builds (--skip-build)"
fi

# Step 5: Preflight check
echo "[STEP 5/6] Running GLM 5.2 preflight..."
python3 scripts/glm52_single_card.py preflight

# Step 6: Run GLM 5.2 Golden vs TD end-to-end verification
echo "[STEP 6/6] Running GLM 5.2 E2E (layers=${LAYERS}, tp=${TP_SIZE}, tokens=${TOKENS}, scope=${SCOPE}, device=${DEVICE_ID})..."
RUN_ARGS=(
  scripts/glm52_single_card.py run
  --layers "${LAYERS}"
  --tp-size "${TP_SIZE}"
  --tokens "${TOKENS}"
  --device-id "${DEVICE_ID}"
  --scope "${SCOPE}"
  --seed "${SEED}"
)
if [[ -n "${MODEL_PATH}" ]]; then
  RUN_ARGS+=(--model-path "${MODEL_PATH}")
fi

python3 "${RUN_ARGS[@]}"
