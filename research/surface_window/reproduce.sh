#!/usr/bin/env bash
set -eu
source "$(dirname -- "$0")/env.sh"
if [ -f "$OUT/freeze.json" ]; then
  echo 'Choose a fresh OUT directory to create another campaign.' >&2
  exit 1
fi
mkdir -p "$OUT/logs"
src=research/surface_window
python "$src/resources_watch.py" &
watch_pid=$!
trap 'kill "$watch_pid" 2>/dev/null || true' EXIT
for idx in {0..8}; do
  python "$src/data.py" "$idx"
  python "$src/data.py" "$idx" --extra
  python "$src/features.py" "$idx" train select cal audit augment confirm
  python "$src/alternatives.py" "$idx" train select cal audit augment confirm
  python "$src/wall.py" "$idx" train select cal audit augment confirm
done
python "$src/legacy.py"
for d in 11 13 15; do
  python "$src/joint.py" "$d" train train
  python "$src/joint.py" "$d" score select cal audit confirm
  python "$src/refine_joint.py" "$d" fit
  python "$src/refine_joint.py" "$d" score select cal audit confirm
done
for tag in initial expanded; do
  splits=(train)
  if [ "$tag" = expanded ]; then splits+=(augment); fi
  for method in aggregates boundary multi student wall wall_student; do
    python "$src/boost.py" fit "$method" "$tag" "${splits[@]}"
    python "$src/boost.py" predict "$method" "$tag" select
    if [ "$tag" = expanded ]; then python "$src/boost.py" predict "$method" "$tag" cal audit confirm; fi
  done
  if [ "$tag" = initial ]; then python "$src/select_model.py" initial; fi
done
python "$src/terminal_trial.py" > "$OUT/logs/terminal_trial"
python "$src/bag.py" fit
python "$src/bag.py" predict select cal audit confirm
python "$src/select_model.py" expanded --freeze
python "$src/predict_visible.py" --verify
python "$src/evaluate.py"
for d in 13 15 11; do python "$src/legacy_objective.py" "$d"; done
python "$src/balanced_evaluation.py"
python -m pytest -q > "$OUT/logs/simulator_tests"
python "$src/report.py"
