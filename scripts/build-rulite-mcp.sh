#!/usr/bin/env bash
# Builds or upgrades AIKitLLC/rul-sqlite's `rulite-mcp` native sidecar (rulite-codegraph) outside git.
# Idempotent: skips the cargo build when the installed binary already reports the pinned revision.
set -euo pipefail

RULITE_REPO="${RULITE_REPO:-https://github.com/AIKitLLC/rul-sqlite.git}"
RULITE_REF="${RULITE_REF:-7e9bfc6a3356453265ead1b7b2fad75976d48582}"
RULITE_INSTALL_DIR="${RULITE_INSTALL_DIR:-${HOME}/.local/bin}"
RULITE_MCP_BIN="${RULITE_MCP_BIN:-${RULITE_INSTALL_DIR}/rulite-mcp}"
RULITE_FORCE_REBUILD="${RULITE_FORCE_REBUILD:-0}"

if [[ -n "${RULITE_BUILD_DIR:-}" ]]; then
  WORK_DIR="${RULITE_BUILD_DIR}"
  mkdir -p "${WORK_DIR}"
  CLEANUP_WORK_DIR=0
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rulite-mcp-build.XXXXXX")"
  CLEANUP_WORK_DIR=1
fi

cleanup() {
  if [[ "${CLEANUP_WORK_DIR}" == "1" ]]; then rm -rf "${WORK_DIR}"; fi
}
trap cleanup EXIT

echo "Fetching ${RULITE_REPO} @ ${RULITE_REF}..."
mkdir -p "${WORK_DIR}"
git -C "${WORK_DIR}" init -q
git -C "${WORK_DIR}" fetch --depth 1 "${RULITE_REPO}" "${RULITE_REF}"
git -C "${WORK_DIR}" checkout -q FETCH_HEAD
PINNED_SHA="$(git -C "${WORK_DIR}" rev-parse --short=8 HEAD)"

smoke_test() {
  printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}\n{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rulite.execute","arguments":{"op":"describe","arguments":{}}}}\n' \
    | "$1" --rows 0 > /dev/null
  echo "rulite-mcp stdio smoke test OK"
}

# Version-gated: --version reports 0.2.0+<build sha>. Reuse an installed binary only when it
# matches the pinned commit; otherwise rebuild/upgrade it in place.
if [[ "${RULITE_FORCE_REBUILD}" != "1" && -x "${RULITE_MCP_BIN}" ]]; then
  INSTALLED_VERSION="$("${RULITE_MCP_BIN}" --version 2>/dev/null || true)"
  if [[ "${INSTALLED_VERSION}" == *"${PINNED_SHA}"* ]]; then
    echo "rulite-mcp ${INSTALLED_VERSION} already matches ${PINNED_SHA}; skipping build."
    smoke_test "${RULITE_MCP_BIN}"
    exit 0
  fi
  echo "Installed rulite-mcp is stale (${INSTALLED_VERSION:-no --version output}); rebuilding for ${PINNED_SHA}..."
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: Rust toolchain (cargo) is required to build rulite-mcp." >&2
  exit 1
fi

echo "Building rulite-mcp (release) at ${PINNED_SHA}..."
cargo build --locked --release --manifest-path "${WORK_DIR}/Cargo.toml" -p rulite-mcp --bin rulite-mcp

mkdir -p "${RULITE_INSTALL_DIR}"
install -m 0755 "${WORK_DIR}/target/release/rulite-mcp" "${RULITE_MCP_BIN}.new.$$"
mv -f "${RULITE_MCP_BIN}.new.$$" "${RULITE_MCP_BIN}"

BUILT_VERSION="$("${RULITE_MCP_BIN}" --version)"
if [[ "${BUILT_VERSION}" != *"${PINNED_SHA}"* ]]; then
  echo "ERROR: built rulite-mcp reports '${BUILT_VERSION}', expected sha ${PINNED_SHA}" >&2
  exit 1
fi
echo "Installed: ${RULITE_MCP_BIN} (${BUILT_VERSION}, $(ls -lh "${RULITE_MCP_BIN}" | awk '{print $5}'))"
smoke_test "${RULITE_MCP_BIN}"
