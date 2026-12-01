#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
if [[ $# -lt 3 ]]; then
    printf '%s\n' 'Usage: bash scripts/train_cascade.sh surface|bb ARGS_FILE OUTPUT_DIRECTORY [TRAINER_OPTIONS...]' >&2
    exit 2
fi
model=$1
file=$2
output=$3
shift 3
case "$model" in
    surface) reference=() ;;
    bb) reference=(--reference "${CASCADE_RESOURCES_DIR:-"$cascade_root/resources"}/bb72_relay_p003.stim") ;;
    *) printf '%s\n' 'Choose surface or bb.' >&2; exit 2 ;;
esac
args=()
while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ -n "$line" && "$line" != \#* ]]; then args+=("$line"); fi
done < "$file"
cascade_run "cascade-train-$model" "${args[@]}" "${reference[@]}" --output "$output" "$@"
