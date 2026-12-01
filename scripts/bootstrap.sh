#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
cascade_find_conda
mode=${1:-cpu}
case "$mode" in
    cpu) index=cpu ;;
    cuda) index=cu128 ;;
    *) printf '%s\n' 'Usage: bash scripts/bootstrap.sh [cpu|cuda]' >&2; exit 2 ;;
esac
decoder=${CASCADE_DECODER_DIR:-"$cascade_root/../cascade-decoder"}
if [[ ! -f "$decoder/pyproject.toml" ]]; then
    printf 'Clone AKTKN/cascade-decoder next to the simulator or set CASCADE_DECODER_DIR.\n' >&2
    exit 1
fi
"$cascade_conda" env update --name "$cascade_env" --file "$cascade_root/environment.yml"
cascade_run python -m pip install --index-url "https://download.pytorch.org/whl/$index" "torch==2.11.0+$index"
cascade_run python -m pip install --no-build-isolation --no-deps -e "$decoder" -e "$cascade_root"
cascade_run python -m pip check
