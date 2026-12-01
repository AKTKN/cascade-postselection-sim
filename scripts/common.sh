#!/usr/bin/env bash

cascade_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cascade_env=cascade_postselection

cascade_find_conda() {
    local candidate
    if [[ -n "${CASCADE_CONDA:-}" ]]; then
        candidate=$CASCADE_CONDA
    elif [[ -n "${CONDA_BASE:-}" ]]; then
        candidate=$CONDA_BASE/bin/conda
    elif command -v conda >/dev/null 2>&1; then
        candidate="$(command -v conda)"
    else
        for candidate in "$HOME"/{anaconda3,miniconda3,miniforge3,mambaforge}/bin/conda /opt/{conda,anaconda3,miniconda3}/bin/conda; do
            [[ ! -x "$candidate" ]] || break
        done
    fi
    if [[ ! -x "$candidate" ]]; then
        printf '%s\n' 'Set CASCADE_CONDA to the executable in an existing Conda installation. See docs/cluster.md.' >&2
        return 1
    fi
    cascade_conda=$candidate
}

cascade_run() {
    cascade_find_conda
    export PYTHONNOUSERSITE=1
    export OMP_NUM_THREADS="${CASCADE_BLAS_THREADS:-1}"
    export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
    "$cascade_conda" run --no-capture-output -n "$cascade_env" "$@"
}
