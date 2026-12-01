#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
mode=cpu
queue=workq
walltime=02:00:00
memory=8gb
cpus=4
resources=
config=
resume=
gpu=
logs="$cascade_root/logs"
dry_run=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) mode=gpu; shift; continue ;;
        --dry-run) dry_run=true; shift; continue ;;
        --config) config=${2:?} ;;
        --resume) resume=${2:?} ;;
        --queue) queue=${2:?} ;;
        --walltime) walltime=${2:?} ;;
        --mem) memory=${2:?} ;;
        --cpus) cpus=${2:?} ;;
        --resources) resources=${2:?} ;;
        --gpu-device) gpu=${2:?} ;;
        --logs) logs=${2:?} ;;
        --conda) export CASCADE_CONDA=${2:?} ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ -n "$config" || -n "$resume" ]] || { printf '%s\n' 'Pass --config FILE or --resume DIRECTORY.' >&2; exit 2; }
[[ "$cpus" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' '--cpus must be positive.' >&2; exit 2; }
if [[ -n "$config" ]]; then config=$(realpath -e -- "$config"); fi
if [[ -n "$resume" ]]; then resume=$(realpath -e -- "$resume"); fi
cascade_find_conda
if [[ -z "$resources" ]]; then
    resources="nodes=1:ppn=$cpus"
    if [[ "$mode" == gpu ]]; then resources+=:gpus=1; fi
fi
mkdir -p -- "$logs"
logs=$(realpath -e -- "$logs")
for value in "$config" "$resume" "$gpu" "$cascade_conda"; do
    [[ "$value" != *,* && "$value" != *$'\n'* ]] || { printf '%s\n' 'PBS variables cannot contain commas or newlines.' >&2; exit 2; }
done
vars="CASCADE_CONDA=$cascade_conda,CASCADE_ALLOCATED_CPUS=$cpus,CONFIG_FILE=$config,RESUME_RUN=$resume,CASCADE_GPU_DEVICE=$gpu"
job=(qsub -q "$queue" -l "$resources" -l "walltime=$walltime" -l "mem=$memory"
     -o "$logs/" -e "$logs/" -v "$vars" "scripts/pbs_$mode.sh")
cd -- "$cascade_root"
if $dry_run; then
    printf '%q ' "${job[@]}"
    printf '\n'
else
    exec "${job[@]}"
fi
