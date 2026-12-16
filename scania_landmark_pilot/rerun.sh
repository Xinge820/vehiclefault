#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd -P)
dir=$(mktemp -d "$source_dir/../scania_landmark_run_XXXXXX")
echo "Outputs: $dir"
cp "$source_dir"/*.py "$dir/"
cd "$dir"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
python -u survey.py | tee survey.log
python -u prepare.py | tee prepare.log
python -u verify.py 2>&1 | tee verify.log
CUDA_VISIBLE_DEVICES="" python -u check_baselines.py | tee check_baselines.log
python -u classical.py 2>&1 | tee classical.log
python -u neural.py Proposed 2>&1 | tee Proposed.log
python -u neural.py LSTM TimesNet 2>&1 | tee baselines.log
python -u evaluate.py | tee metrics.log
python -u plot.py

python -u replay.py Proposed 2>&1 | tee replay_main.log
python -u replay.py LSTM TimesNet 2>&1 | tee replay_baselines.log
python -u routing.py | tee routing.log
