#!/usr/bin/env sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export MPLCONFIGDIR="${TMPDIR:-/tmp}/opre-matplotlib"
mkdir -p "$MPLCONFIGDIR"

python "$ROOT/figures/scripts/plot_orbit_families.py" --formats pdf
python "$ROOT/figures/scripts/plot_occultation_geometry.py" --formats pdf
python "$ROOT/figures/scripts/plot_signal_discretization.py" --formats pdf
python "$ROOT/figures/scripts/plot_orbit_family_stacked_area.py" --formats pdf

