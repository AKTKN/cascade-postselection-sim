#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
run="$cascade_root/runs/smoke_plotting_50k"
cd -- "$cascade_root"
if [[ -f "$run/run.json" ]]; then
    if ! cascade_run python -c '
import json
from pathlib import Path
import sys

state = json.loads((Path(sys.argv[1]) / "run.json").read_text())
signature = state["signature"]
if not (state["stage"] == "run"
        and signature["name"] == "paired-bb72-c6p-plotting-smoke"
        and signature["execution"]["shots"] == 50_000
        and state["completed_shots"] == 50_000):
    sys.exit(1)
' "$run"; then
        cascade_run cascade-postselection resume "$run"
    fi
else
    cascade_run cascade-postselection run configs/smoke_plotting_50k.yaml
fi
cascade_run cascade-postselection analyze "$run"
cascade_run cascade-postselection plot-sweep configs/physical_error_plot.yaml
cascade_run python scripts/verify_plotting_smoke.py "$run"
