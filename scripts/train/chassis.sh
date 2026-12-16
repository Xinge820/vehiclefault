#!/usr/bin/env bash
set -euo pipefail
if [[ ${COMPARISON_DISPATCHED:-0} != 1 ]]; then
    exec bash "$(dirname "$0")/../train.sh" chassis "$@"
fi
exec "${PYTHON:-python}" "$(dirname "$0")/../lib/train_classification.py" chassis
