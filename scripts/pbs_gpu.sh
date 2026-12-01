#!/usr/bin/env bash
#PBS -N cascade_gpu
#PBS -q workq
#PBS -l nodes=1:ppn=4:gpus=1
#PBS -l walltime=02:00:00
#PBS -l mem=8gb
# Set the local site GPU resource syntax here or use submit_pbs.sh --resources.
set -euo pipefail
exec bash "${PBS_O_WORKDIR:?PBS_O_WORKDIR is required}/scripts/pbs_job.sh"
