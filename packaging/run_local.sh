#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "ERROR: Python 3.11+ not found. Please install Python 3.13 or use Docker." >&2
    exit 1
fi

VENV_PYTHON="${PROJECT_ROOT}/.venv/bin/python"
if [ ! -x "${VENV_PYTHON}" ]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    "${PYTHON_BIN}" -m venv .venv
fi

echo "[2/3] Installing dependencies..."
"${VENV_PYTHON}" -m pip install --upgrade pip --quiet
if ! "${VENV_PYTHON}" -m pip install -r requirements.txt --quiet; then
    echo "Pinned requirements.txt failed on this Python version; falling back to packaging/requirements-portable.txt..."
    "${VENV_PYTHON}" -m pip install -r packaging/requirements-portable.txt
fi

echo "[3/3] Verifying environment and running main.py..."
"${VENV_PYTHON}" packaging/verify_env.py
"${VENV_PYTHON}" main.py "$@"
