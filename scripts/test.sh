#!/usr/bin/env bash
set -euo pipefail
if (( $# == 0 )); then set -- all; fi
exec bash "$(dirname "$0")/lib/run.sh" test "$@"
