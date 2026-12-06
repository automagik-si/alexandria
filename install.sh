#!/usr/bin/env bash
set -euo pipefail

# Install the `alex` CLI from Alexandria (one pairing for any supported coding harness).
#
# Usage:
#   ./install.sh [--prefix DIR] [--symlink]
#   curl -fsSL https://raw.githubusercontent.com/automagik-si/alexandria/dev/install.sh | bash

SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [ -n "$SCRIPT_DIR" ] && [ -x "$SCRIPT_DIR/tools/alex-cli/install.sh" -o -f "$SCRIPT_DIR/tools/alex-cli/install.sh" ]; then
  exec bash "$SCRIPT_DIR/tools/alex-cli/install.sh" "$@"
fi

RAW_URL="${ALEXANDRIA_INSTALL_URL:-https://raw.githubusercontent.com/automagik-si/alexandria/dev/tools/alex-cli/install.sh}"
command -v curl >/dev/null 2>&1 || { echo "error: curl is required for remote install" >&2; exit 1; }
exec bash -c "$(curl -fsSL "$RAW_URL")" -- "$@"
