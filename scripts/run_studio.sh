#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${RUFLEX_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'RuFLEX Studio: Python environment missing. Run bash INSTALL.sh first.\n' >&2
  exit 1
fi
unset PYTHONHOME PYTHONPATH
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON_BIN" -B "$ROOT/scripts/run_studio_linux.py" "$@"
