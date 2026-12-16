#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python -u downstream.py 2>&1 | tee downstream.log
python -u training_validation.py 2>&1 | tee training_validation.log
python 整理结果.py
python ../../汇总.py
