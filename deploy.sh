#!/usr/bin/env bash
# Top-level one-command launcher for automagik-si/alexandria local inference recipes.
# Routes to models/<model>/deploy.sh (default: inkling2-mini).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_FAMILY="inkling2-mini"
PASS_ARGS=()

usage() {
  cat <<EOF
Usage: ./deploy.sh [--model <family>] [model-deployer-options...]

Available model families:
$(ls -1 "$ROOT/models/" | sed 's/^/  - /')

Example:
  ./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run

Run './deploy.sh --model <family> --help' for model-specific flags.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_FAMILY="$2"
      shift 2
      ;;
    -h|--help)
      if [[ ${#PASS_ARGS[@]} -eq 0 && "$MODEL_FAMILY" == "inkling2-mini" ]]; then
        usage
        exit 0
      fi
      PASS_ARGS+=("$1")
      shift
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

DEPLOYER="$ROOT/models/$MODEL_FAMILY/deploy.sh"
if [[ ! -x "$DEPLOYER" ]]; then
  echo "No executable deploy.sh found for model family '$MODEL_FAMILY' at $DEPLOYER." >&2
  echo "Available model families:" >&2
  ls -1 "$ROOT/models/" >&2
  exit 1
fi

exec "$DEPLOYER" "${PASS_ARGS[@]}"
