#!/usr/bin/env bash
# Execute in a fresh sibling of b2 containing just the B3 code and protocol notes.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for obj in calendar extra.npz rank levels both rotate scores.csv; do
  if [[ -e "$obj" ]]; then echo "Existing B3 outputs in this directory" >&2; exit 1; fi
done
(cd ../b2 && sha256sum -c --quiet manifest.sha256)
lock=/tmp/vehicle-reproduction-revision.gpu.lock
python -u features.py 2>&1 | tee features.log
python -u probe.py 2>&1 | tee probe.log
python -u augment.py 2>&1 | tee augment.log
python -u audit.py 2>&1 | tee audit.log
flock "$lock" python -u fit_b3.py rank 2>&1 | tee rank.log
flock "$lock" python -u fit_b3.py levels both 2>&1 | tee levels_both.log
flock "$lock" python -u fit_rotate.py 2>&1 | tee rotate.log
python -u measure.py 2>&1 | tee measure.log
python -u blend.py 2>&1 | tee blend.log
python -u bound.py 2>&1 | tee bound.log
python -u plot.py
