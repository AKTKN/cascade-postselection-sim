#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
result="$(cascade_run cascade-postselection run "$@")"
printf '%s\n' "$result"
cascade_run cascade-postselection analyze "$result"
