#!/usr/bin/env bash
set -euo pipefail

# Install the `alex` universal pairing & harness launcher CLI (zero external Python deps).
#
# Usage:
#   ./tools/alex-cli/install.sh [--prefix DIR] [--symlink]
#   curl -fsSL https://raw.githubusercontent.com/automagik-si/alexandria/dev/tools/alex-cli/install.sh | bash

REPO_URL="${ALEXANDRIA_REPO:-https://github.com/automagik-si/alexandria.git}"
REPO_REF="${ALEXANDRIA_REF:-dev}"
PREFIX="${ALEX_INSTALL_DIR:-$HOME/.local/bin}"
DATA_DIR="${ALEX_CLI_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/alex-cli}"
SYMLINK=0

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Options:
  --prefix DIR    Install `alex` launcher into DIR (default: ~/.local/bin or $ALEX_INSTALL_DIR)
  --data-dir DIR  Copy alex-cli package files into DIR (default: ~/.local/share/alex-cli)
  --symlink       Symlink directly to the local checkout's tools/alex-cli/alex
  --repo URL      Git repository URL for remote installs
  --ref REF       Git branch/tag for remote installs (default: dev)
  -h, --help      Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --symlink)
      SYMLINK=1
      shift
      ;;
    --repo)
      REPO_URL="$2"
      shift 2
      ;;
    --ref)
      REPO_REF="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

command -v python3 >/dev/null 2>&1 || { echo "error: python3 (3.10+) is required" >&2; exit 1; }
python3 -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null || {
  echo "error: python3 3.10+ is required (found $(python3 --version 2>&1))" >&2
  exit 1
}

SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

CLEANUP_DIR=""
cleanup() {
  if [ -n "$CLEANUP_DIR" ] && [ -d "$CLEANUP_DIR" ]; then
    rm -rf "$CLEANUP_DIR"
  fi
}
trap cleanup EXIT

CLI_SRC=""
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/alex" ] && [ -d "$SCRIPT_DIR/alex_cli" ]; then
  CLI_SRC="$SCRIPT_DIR"
elif [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/tools/alex-cli/alex" ] && [ -d "$SCRIPT_DIR/tools/alex-cli/alex_cli" ]; then
  CLI_SRC="$SCRIPT_DIR/tools/alex-cli"
else
  if [ "$SYMLINK" -eq 1 ]; then
    echo "error: --symlink requires running inside a local alexandria checkout" >&2
    exit 1
  fi
  command -v git >/dev/null 2>&1 || { echo "error: git is required for remote install" >&2; exit 1; }
  CLEANUP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/alex-cli-install.XXXXXX")"
  echo "Cloning $REPO_URL ($REPO_REF)..."
  git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$CLEANUP_DIR/src"
  CLI_SRC="$CLEANUP_DIR/src/tools/alex-cli"
fi

mkdir -p "$PREFIX"
DST="$PREFIX/alex"

if [ "$SYMLINK" -eq 1 ]; then
  chmod +x "$CLI_SRC/alex"
  ln -sf "$CLI_SRC/alex" "$DST"
  echo "Linked $DST -> $CLI_SRC/alex"
else
  rm -rf "$DATA_DIR"
  mkdir -p "$DATA_DIR"
  cp -R "$CLI_SRC/alex_cli" "$DATA_DIR/alex_cli"
  install -m 0755 "$CLI_SRC/alex" "$DATA_DIR/alex"
  ln -sf "$DATA_DIR/alex" "$DST"
  echo "Installed $DATA_DIR and linked $DST -> $DATA_DIR/alex"
fi

echo ""
"$DST" --version
case ":$PATH:" in
  *":$PREFIX:"*) ;;
  *)
    echo "note: $PREFIX is not in your PATH. Add it to your shell profile:"
    echo "  export PATH=\"$PREFIX:\$PATH\""
    ;;
esac
echo "Done. Run 'alex login' or 'alex harnesses' to pair any supported harness."
