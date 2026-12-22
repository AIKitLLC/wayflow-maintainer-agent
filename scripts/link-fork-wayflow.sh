#!/usr/bin/env bash
# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
#
# Links an editable `wayflowcore` checkout from $WAYFLOW_FORK_DIR (AIKitLLC/wayflow)
# into `.dogfood-venv` and runs the self-rebuild gen N -> N+1 verification loop.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORK_DIR="${WAYFLOW_FORK_DIR:-}"
VENV_DIR="${DOGFOOD_VENV_DIR:-${REPO_ROOT}/.dogfood-venv}"
MANIFEST_OUT="${MANIFEST_OUT:-${REPO_ROOT}/out/runtime-manifest.json}"
CHECK_ONLY=false

usage() {
  cat <<'EOF'
Usage: scripts/link-fork-wayflow.sh [--fork-dir <dir>] [--venv-dir <dir>] [--manifest-out <file>] [--check-only]

Reads WAYFLOW_FORK_DIR (default: empty -> compat mode), installs editable wayflowcore
via `uv` (or python3 -m venv + pip fallback), and executes:
  python3 -m wayflow_maintainer --mode rebuild-and-rerun
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fork-dir) FORK_DIR="$2"; shift 2 ;;
    --venv-dir) VENV_DIR="$2"; shift 2 ;;
    --manifest-out) MANIFEST_OUT="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown flag '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1

if [[ -z "${FORK_DIR}" ]]; then
  echo "WAYFLOW_FORK_DIR not set; running self-rebuild check in compat mode."
  if [[ "${CHECK_ONLY}" == "true" ]]; then
    PYTHONPATH="${REPO_ROOT}" python3 -m wayflow_maintainer --mode selfcheck
  else
    PYTHONPATH="${REPO_ROOT}" python3 -m wayflow_maintainer --mode rebuild-and-rerun --manifest-out "${MANIFEST_OUT}"
  fi
  exit 0
fi

if [[ ! -d "${FORK_DIR}/wayflowcore" ]]; then
  echo "ERROR: ${FORK_DIR}/wayflowcore not found" >&2
  exit 2
fi

if [[ "${CHECK_ONLY}" == "true" ]]; then
  PYTHONPATH="${REPO_ROOT}" python3 -m wayflow_maintainer --mode selfcheck --fork-dir "${FORK_DIR}"
  exit 0
fi

if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    uv venv "${VENV_DIR}"
  fi
  uv pip install --python "${VENV_DIR}/bin/python" -e "${FORK_DIR}/wayflowcore"
else
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/python" -m pip install --no-build-isolation -e "${FORK_DIR}/wayflowcore"
fi

PYTHONPATH="${REPO_ROOT}" "${VENV_DIR}/bin/python" -m wayflow_maintainer \
  --mode rebuild-and-rerun \
  --fork-dir "${FORK_DIR}" \
  --manifest-out "${MANIFEST_OUT}"
