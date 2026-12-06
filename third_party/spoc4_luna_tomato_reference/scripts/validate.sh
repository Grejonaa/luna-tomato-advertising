
#!/usr/bin/env sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export MPLCONFIGDIR="${TMPDIR:-/tmp}/opre-matplotlib"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/opre-cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
python "$ROOT/src/validate_results.py" --check-reported
