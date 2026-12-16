#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

for dataset in scania/seed42 ncmapss/seed42 aps/seed42 chassis/seed42 battery; do
    (cd "$dataset" && sha256sum -c SHA256SUMS)
done

(cd scania/seed42 && python -u downstream.py 2>&1 | tee downstream.log)
(cd scania/seed42 && python -u training_validation.py 2>&1 | tee training_validation.log)
python scania/seed42/整理结果.py
python -u ncmapss/seed42/复测.py --device cuda 2>&1 | tee ncmapss/seed42/复测.log
for dataset in aps chassis; do
    python -u 复测分类.py "$dataset" --device cuda 2>&1 | tee "$dataset/seed42/复测.log"
done
python -u battery/evaluate.py --device cuda --batch-size 16 2>&1 | tee battery/eval.log
python 汇总.py
