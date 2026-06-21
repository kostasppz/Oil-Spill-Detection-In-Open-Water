#!/bin/bash
# Runs automatically after a task merges.
# Keep idempotent, non-interactive and fast.
set -e

# Sync Python dependencies if pyproject.toml / uv.lock changed.
if command -v uv >/dev/null 2>&1 && [ -f "pyproject.toml" ]; then
  uv sync --frozen 2>/dev/null || uv sync
fi
