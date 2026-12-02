#!/usr/bin/env bash
# One-command Inkling-2-Mini consumer GPU deployer.
# Detects GPUs via nvidia-smi, matches a verified profile under gpus/, verifies
# SM89 patches & non-destructive vllm.general_plugins overlays, and launches vLLM.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Mini}"
VENV_DIR="${VENV_DIR:-}"
GPU_SLUG="${GPU_SLUG:-auto}"
PROFILE_NAME="${PROFILE_NAME:-default}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
CPU_KV_OFFLOAD_GB="${CPU_KV_OFFLOAD_GB:-0}"
APPLY_PATCHES="1"
DRY_RUN="0"

usage() {
  cat <<EOF
Usage: ./deploy.sh --model-dir <path> --venv <path> [options]

Options:
  --model-dir PATH           Path to Inkling-2-Mini NVFP4 checkpoint directory (required)
  --served-model-name NAME   OpenAI served model ID (default: thinkingmachines/Inkling-2-Mini)
  --venv PATH                Path to vLLM Python virtualenv (required)
  --gpu SLUG                 GPU profile folder under gpus/ (default: auto-detect)
  --profile NAME             Profile variant inside gpus/<slug>/ (e.g. 262k-dspark-s8-dynspec, 200k-dspark-s16-dynspec)
  --host ADDR          Bind host (default: 127.0.0.1)
  --port PORT          Bind port (default: 8000)
  --cpu-kv-offload-gb N  Enable SimpleCPUOffloadConnector with N GiB pinned CPU RAM (e.g. 24 for ~900k hot BF16 KV tokens)
  --no-patch           Do not modify vLLM site-packages (check only)
  --dry-run            Print detected GPU, profile, and exact vllm command without starting
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --gpu) GPU_SLUG="$2"; shift 2 ;;
    --profile) PROFILE_NAME="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --cpu-kv-offload-gb) CPU_KV_OFFLOAD_GB="$2"; shift 2 ;;
    --no-patch) APPLY_PATCHES="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL_DIR" || -z "$VENV_DIR" ]]; then
  echo "Error: --model-dir and --venv are required." >&2
  usage >&2
  exit 2
fi

detect_gpu_slug() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "unknown"
    return
  fi
  local count name vram
  count="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr '[:upper:]' '[:lower:]')"
  vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$name" == *"4060 ti"* && "$vram" -ge 15000 && "$count" -eq 2 ]]; then
    echo "rtx-4060-ti-16gb-x2"
  else
    echo "custom-${count}x"
  fi
}

if [[ "$GPU_SLUG" == "auto" ]]; then
  GPU_SLUG="$(detect_gpu_slug)"
fi

GPU_DIR="$ROOT/gpus/$GPU_SLUG"
if [[ ! -d "$GPU_DIR" ]]; then
  echo "No verified profile folder found for '$GPU_SLUG' under $ROOT/gpus/." >&2
  echo "Available GPU folders:" >&2
  ls -1 "$ROOT/gpus/" >&2
  echo "Tip: copy gpus/_template and size KV_BYTES with 'python3 capacity.py'." >&2
  exit 1
fi

if [[ "$PROFILE_NAME" == "default" ]]; then
  PROFILE_FILE="$GPU_DIR/profile-default.env"
else
  PROFILE_FILE="$GPU_DIR/profile-${PROFILE_NAME}.env"
fi

if [[ ! -f "$PROFILE_FILE" ]]; then
  echo "Profile file not found: $PROFILE_FILE" >&2
  echo "Available profiles in $GPU_DIR:" >&2
  ls -1 "$GPU_DIR"/profile-*.env >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$PROFILE_FILE"

PY="$VENV_DIR/bin/python"
VLLM_BIN="$VENV_DIR/bin/vllm"

# Check / apply SM89 patches if profile requests them
if [[ "${NEEDS_SM89_PATCHES:-0}" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[check] SM89 patches required (NEEDS_SM89_PATCHES=1)"
  elif [[ "$APPLY_PATCHES" == "0" ]]; then
    python3 "$ROOT/patches/vllm-sm89/apply_patches.py" --venv "$VENV_DIR" --check
  else
    python3 "$ROOT/patches/vllm-sm89/apply_patches.py" --venv "$VENV_DIR"
  fi
fi

# Assemble non-destructive PYTHONPATH plugin overlays
OVERLAY_PATH=""
if [[ "${USE_CONV_TAIL_FIX:-0}" == "1" ]]; then
  OVERLAY_PATH="$ROOT/plugins/conv-tail-fix"
fi
if [[ "${LMARK_SM89_LL_GEMM:-0}" == "1" || "${LMARK_SM89_NO_TMA:-0}" == "1" || "${LMARK_SM89_ADA_STAGES:-0}" == "1" ]]; then
  OVERLAY_PATH="${OVERLAY_PATH:+${OVERLAY_PATH}:}$ROOT/plugins/sm89-opt"
fi

CMD=(
  "$PY" "$VLLM_BIN" serve "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST" --port "$PORT"
  --tensor-parallel-size "${TP_SIZE:-2}"
  --reasoning-parser inkling
  --language-model-only
  --max-model-len "${MAX_LEN:-262144}"
  --max-num-seqs "${MAX_SEQS:-8}"
  --max-num-batched-tokens "${BATCH:-1024}"
  --gpu-memory-utilization "${GPU_UTIL:-0.98}"
  --kv-cache-memory-bytes "${KV_BYTES:-5250000000}"
  --enable-auto-tool-choice
  --tool-call-parser inkling
  --enable-prompt-tokens-details
)

if [[ "${ENABLE_EP:-1}" == "1" ]]; then
  CMD+=(--enable-expert-parallel)
fi
if [[ "${CPU_KV_OFFLOAD_GB}" != "0" && -n "${CPU_KV_OFFLOAD_GB}" ]]; then
  CMD+=(--kv-offloading-backend native --kv-offloading-size "${CPU_KV_OFFLOAD_GB}")
fi
if [[ "${ASYNC_SCHEDULING:-0}" != "1" ]]; then
  CMD+=(--no-async-scheduling)
fi
if [[ -n "${MAX_DECODE_CUDAGRAPH_TOKENS:-}" || -n "${MAX_PREFILL_CUDAGRAPH_TOKENS:-}" ]]; then
  COMP_JSON="{"
  if [[ -n "${MAX_DECODE_CUDAGRAPH_TOKENS:-}" ]]; then
    COMP_JSON+="\"max_decode_cudagraph_capture_tokens\":${MAX_DECODE_CUDAGRAPH_TOKENS}"
  fi
  if [[ -n "${MAX_PREFILL_CUDAGRAPH_TOKENS:-}" ]]; then
    [[ "$COMP_JSON" != "{" ]] && COMP_JSON+=","
    COMP_JSON+="\"max_prefill_cudagraph_capture_tokens\":${MAX_PREFILL_CUDAGRAPH_TOKENS}"
  fi
  COMP_JSON+="}"
  CMD+=(--compilation-config "$COMP_JSON")
fi
if [[ "${SPEC:-0}" == "1" ]]; then
  SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS:-7},\"draft_sample_method\":\"probabilistic\""
  if [[ -n "${SPEC_PER_BATCH:-}" ]]; then
    SPEC_JSON+=",\"num_speculative_tokens_per_batch_size\":${SPEC_PER_BATCH}"
  fi
  if [[ -n "${REJECTION_SAMPLE_METHOD:-}" ]]; then
    SPEC_JSON+=",\"rejection_sample_method\":\"${REJECTION_SAMPLE_METHOD}\""
  fi
  SPEC_JSON+="}"
  CMD+=(--speculative-config "$SPEC_JSON")
fi

echo "=== Inkling-2-Mini Consumer GPU Deploy ==="
echo "GPU folder : $GPU_SLUG"
echo "Profile    : $(basename "$PROFILE_FILE")"
echo "Served ID  : $SERVED_MODEL_NAME"
echo "Endpoint   : http://$HOST:$PORT/v1"
echo "Plugins    : ${OVERLAY_PATH:-none}"
if [[ "${CPU_KV_OFFLOAD_GB}" != "0" && -n "${CPU_KV_OFFLOAD_GB}" ]]; then
  echo "CPU Offload: SimpleCPUOffloadConnector (${CPU_KV_OFFLOAD_GB} GiB pinned RAM)"
fi
echo "Command    : ${CMD[*]}"

if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

export TRITON_NO_PDL="${TRITON_NO_PDL:-1}"
export INKLING_CONV_TAIL="${INKLING_CONV_TAIL:-0}"
export LMARK_SM89_LL_GEMM="${LMARK_SM89_LL_GEMM:-0}"
export LMARK_SM89_NO_TMA="${LMARK_SM89_NO_TMA:-0}"
export LMARK_SM89_ADA_STAGES="${LMARK_SM89_ADA_STAGES:-0}"
if [[ "${CPU_KV_OFFLOAD_GB}" != "0" && -n "${CPU_KV_OFFLOAD_GB}" ]]; then
  export VLLM_USE_SIMPLE_KV_OFFLOAD=1
fi
if [[ -n "$OVERLAY_PATH" ]]; then
  export PYTHONPATH="${OVERLAY_PATH}${PYTHONPATH:+:$PYTHONPATH}"
fi

exec "${CMD[@]}"
