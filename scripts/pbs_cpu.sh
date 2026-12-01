#!/usr/bin/env bash
#PBS -N cascade_cpu
#PBS -q workq
#PBS -l nodes=1:ppn=4
#PBS -l walltime=02:00:00
#PBS -l mem=8gb
set -euo pipefail
exec bash "${PBS_O_WORKDIR:?PBS_O_WORKDIR is required}/scripts/pbs_job.sh"
