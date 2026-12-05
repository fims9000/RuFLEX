#!/usr/bin/env bash
# Install this checkout only; never use sudo or change the global Python environment.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

fail() { printf 'RuFLEX: %s\n' "$*" >&2; return 1; }

install_studio() {
  printf 'RuFLEX V1.4 Mint Studio / Ribbon - Linux x64\n'
  [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail 'This distribution requires Linux x86_64.'
  local bootstrap="${RUFLEX_BOOTSTRAP_PYTHON:-python3}"
  command -v "$bootstrap" >/dev/null || fail 'Install Python 3.11+ and its venv module first.'
  "$bootstrap" -c 'import sys,struct; assert sys.version_info >= (3,11) and struct.calcsize("P") == 8, "Python 3.11+ x64 required"; print(sys.version)'
  command -v node >/dev/null && command -v npm >/dev/null || fail 'Install a supported Node.js with npm first (see START_HERE_RU.md).'
  node frontend/scripts/check-node-version.mjs
  npm --version
  command -v sha256sum >/dev/null || fail 'sha256sum (coreutils) is required.'
  local expected='bb9bdd29e48634563c5cfb71b01b2544b8f5ba831a96f86bebda7f13e406423f'
  printf '%s  frontend/package-lock.json\n' "$expected" | sha256sum --check -
  unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
  export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  export PIP_DISABLE_PIP_VERSION_CHECK=1
  if [[ ! -e .venv && ! -L .venv ]]; then
    "$bootstrap" -m venv .venv || fail 'Could not create .venv. Install the Python venv/ensurepip package for your distribution.'
  fi
  [[ ! -L .venv && -f .venv/pyvenv.cfg && -x .venv/bin/python ]] || fail 'Invalid existing .venv. Use a fresh extracted directory; existing data is not deleted.'
  local python="$ROOT/.venv/bin/python"
  "$python" -c 'import sys,struct,pathlib; assert sys.prefix != sys.base_prefix and pathlib.Path(sys.prefix).resolve() == pathlib.Path(sys.argv[1]).resolve() and sys.version_info >= (3,11) and struct.calcsize("P") == 8' "$ROOT/.venv"
  export PIP_REQUIRE_VIRTUALENV=1
  # CPU wheels avoid downloading a separate CUDA stack for a normal local install.
  # PyTorch CPU supports the same existing model operations; do not change the source requirement.
  "$python" -m pip install --no-input --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3'
  "$python" -m pip install --no-input --prefer-binary -e '.[dev,studio]'
  "$python" -m pip check
  "$python" -m pip freeze
  PYTHONPATH="$ROOT/src" "$python" -B -c 'import ruflex.api.main, uvicorn; print("RuFLEX API import OK")'
  (
    cd frontend
    # A fresh platform-specific dependency tree from the exact verified lock.
    npm ci --include=dev --include=optional --no-audit
    VITE_RUFLEX_UI_LANG=ru VITE_RUFLEX_WINDOWS_ALPHA=0 VITE_RUFLEX_API_URL=http://127.0.0.1:8010 npm run build
  )
  printf '%s  frontend/package-lock.json\n' "$expected" | sha256sum --check -
  printf '\nINSTALL_OK: Python dependencies and Studio build are ready.\n'
}

# Keep the terminal output and an installation log; preserve the real status.
# Do not put install_studio in an if/|| condition: that disables errexit in Bash functions.
install_studio 2>&1 | tee "$ROOT/install.log"
if [[ "${RUFLEX_INSTALL_ONLY:-0}" == 1 || "${1:-}" == --install-only ]]; then
  exit 0
fi
unset RUFLEX_PYTHON
exec bash "$ROOT/START.sh"
