#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${BASELINE_BLAS_THREADS:-2}"
export HF_HUB_OFFLINE=1
for group in battery classification ncmapss; do
    (cd "$group" && sha256sum -c SHA256SUMS)
done
(cd battery && python -u evaluate.py --device cuda 2>&1 | tee 复测.log)
(cd classification && python -u 复测.py --device cuda)
(cd ncmapss && python -u 复测.py --device cuda 2>&1 | tee 复测.log)
(cd ncmapss && python -u 表10复测.py --device cuda 2>&1 | tee 表10运行.log)
(cd ncmapss/trees && sha256sum -c SHA256SUMS && python -u 复测.py --device cpu)
if [[ -f ncmapss/trees/rf_ds02_seed42.joblib ]]; then
    (cd ncmapss/trees && python -u 诊断RF.py)
fi
(cd ncmapss && python -c 'from 复测 import summarize; summarize()')
(cd scania && bash 复测.sh)
python ../汇总.py
python ../论文对照/整理对照.py
