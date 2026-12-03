#!/usr/bin/env bash
# Launch only; no installation or dependency changes.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/run_studio.sh" "$@"
