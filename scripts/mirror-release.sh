#!/usr/bin/env bash
set -euo pipefail

# Verify and push Alexandria's main branch to origin (plus any optional remotes in ALEXANDRIA_MIRROR_REMOTES).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Running full Alexandria verification gate before push..."
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-all.py

REMOTES="${ALEXANDRIA_MIRROR_REMOTES:-origin}"
for remote in $REMOTES; do
  if git remote get-url "$remote" >/dev/null 2>&1; then
    echo "==> Pushing main -> $remote ($(git remote get-url "$remote"))"
    git push "$remote" main
  else
    echo "WARN: remote '$remote' not configured; skipping" >&2
  fi
done

echo "==> SHA-256 verification checksums for core feeds:"
sha256sum alex-catalog.json scrolls.json recipes.json gpu-economics.json jerry-pools.json canaries.json sustainability/grid-factors.json
