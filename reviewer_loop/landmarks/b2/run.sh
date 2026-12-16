#!/usr/bin/env bash
# Run only in a fresh copy of the b2 code directory with its sibling dependencies.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for dir in data fits cross clock_inputs; do
    if [ -e "$dir" ]; then echo "Existing output: $dir" >&2; exit 1; fi
done
lock=/tmp/vehicle-reproduction-revision.gpu.lock
python -u prepare_b2.py data 2>&1 | tee prepare.log
python -u checks.py 2>&1 | tee checks.log
python -u clock_baseline.py 2>&1 | tee baseline.log
flock "$lock" python -u train_b2.py 2>&1 | tee train.log
python -u analyze.py 2>&1 | tee analysis.log
python -u age_pairs.py 2>&1 | tee age_pairs.log
flock "$lock" python -u clock_inputs.py 2>&1 | tee clock_inputs.log
python -u cross_prepare.py 2>&1 | tee cross_prepare.log
flock "$lock" python -u cross_score.py 2>&1 | tee cross_score.log
python artifacts.py
sha256sum -c --quiet manifest.sha256
