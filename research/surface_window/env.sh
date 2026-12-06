# Source from bash. The existing Conda environment and adjacent checkouts were used for this run.
research_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$research_root" || return 1
export OUT="${OUT:-$research_root/runs/surface-competition-20261205}"
export PATH="${CASCADE_ENV_BIN:-$HOME/anaconda3/envs/cascade_postselection/bin}:$PATH"
export PYTHONPATH="$research_root/src:$research_root/../cascade-decoder/src:$research_root/../qec-benchmark-catalog/src:$research_root/runs/open-window-reproduction/deps:$research_root/resources/legacy/open_window_learning_d11/open_window_learning/src${PYTHONPATH:+:$PYTHONPATH}"
export CATBOOST_SITE="${CATBOOST_SITE:-$HOME/anaconda3/envs/kagglle/lib/python3.12/site-packages}"
export QEC_BENCHMARK_CATALOG_CACHE="$research_root/runs/open-window-reproduction/catalog-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
