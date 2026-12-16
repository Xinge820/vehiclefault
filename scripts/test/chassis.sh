#!/usr/bin/env bash
set -euo pipefail
if [[ ${COMPARISON_DISPATCHED:-0} != 1 ]]; then
    exec bash "$(dirname "$0")/../test.sh" chassis "$@"
fi
exec "${PYTHON:-python}" "$(dirname "$0")/../lib/test_classification.py" chassis
