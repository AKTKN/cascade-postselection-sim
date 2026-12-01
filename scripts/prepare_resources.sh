#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
cascade_run python -m cascade_postselection.resources     --directory "${CASCADE_RESOURCES_DIR:-"$cascade_root/resources"}"     --decoder "${CASCADE_DECODER_DIR:-"$cascade_root/../cascade-decoder"}" "$@"
