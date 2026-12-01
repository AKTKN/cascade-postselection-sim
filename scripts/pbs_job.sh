#!/usr/bin/env bash
set -euo pipefail
cd -- "${PBS_O_WORKDIR:?PBS_O_WORKDIR is required}"
source scripts/common.sh
export CASCADE_ALLOCATED_CPUS="${CASCADE_ALLOCATED_CPUS:-${PBS_NCPUS:-}}"
if [[ -n "${CASCADE_GPU_DEVICE:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$CASCADE_GPU_DEVICE"
fi
if [[ -n "${RESUME_RUN:-}" ]]; then
    if [[ -n "${CONFIG_FILE:-}" ]]; then
        cascade_run cascade-postselection resume "$RESUME_RUN" --config "$CONFIG_FILE"
    else
        cascade_run cascade-postselection resume "$RESUME_RUN"
    fi
else
    cascade_run cascade-postselection run "${CONFIG_FILE:?CONFIG_FILE is required for a new job}"
fi
