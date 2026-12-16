#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
case "${1:-}" in ""|--three-seeds) ;; *) echo "Usage: bash run.sh [--three-seeds]" >&2; exit 2;; esac
root=$(mktemp -d "$PWD/reproduction-XXXXXX")
echo "$root"
out="$root/run42"
mkdir "$out"
CUDA_VISIBLE_DEVICES="" python -u checks.py 2>&1 | tee "$out/checks.log"
CUDA_VISIBLE_DEVICES="" python -u smoke.py 2>&1 | tee "$out/smoke.log"
python -u train.py --out "$out" V1 2>&1 | tee "$out/V1.log"
python -u train.py --out "$out" V2 2>&1 | tee "$out/V2.log"
python -u train.py --out "$out" LSTM TimesNet 2>&1 | tee "$out/baselines.log"
python -u replay.py --out "$out" V1 V2 LSTM TimesNet 2>&1 | tee "$out/replay.log"
python -u compare.py --out "$out" | tee "$out/metrics.log"
if [[ ${1:-} == --three-seeds ]]; then
    for seed in 1 2; do
        folder="$root/run$seed"
        mkdir "$folder"
        python -u train.py --out "$folder" --seed "$seed" V2 LSTM TimesNet 2>&1 | tee "$folder/train.log"
        python -u replay.py --out "$folder" V2 LSTM TimesNet 2>&1 | tee "$folder/replay.log"
    done
    python -u summarize.py --root "$root" | tee "$root/summary.log"
    python -u outcomes.py --root "$root" | tee "$root/outcomes.log"
    python -u plot.py --root "$root"
fi
