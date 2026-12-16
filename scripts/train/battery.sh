#!/usr/bin/env bash
set -euo pipefail
if [[ ${COMPARISON_DISPATCHED:-0} != 1 ]]; then
    exec bash "$(dirname "$0")/../train.sh" battery "$@"
fi
exec "$PYTHON" "$(dirname "$0")/../lib/battery.py" "train"
