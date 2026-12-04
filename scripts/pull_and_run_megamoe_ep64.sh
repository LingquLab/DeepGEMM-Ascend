#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
bash "$scripts/megamoe_git.sh" -C "$scripts/.." pull --ff-only
exec bash -lc 'exec python3 "$@"' megamoe-ep64 "$scripts/run_megamoe_ep64.py" "$@"
