#!/bin/bash
# 底盘 5 类分类: LSTM / GRU / SVM / RF 单 seed 实验 (seed=42)
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p logs/seed42 checkpoints/seed42
CSV="../dataset/chassis/brake_system_timeseries_long.csv"
SEED=42

# ---- LSTM ----
echo "############################################################"
echo "###  LSTM (seed=$SEED)  ($(date +'%F %T'))"
echo "############################################################"
python -u baselines/run_baselines.py \
  --train_csv "$CSV" \
  --models lstm \
  --seed $SEED \
  --ckpt_dir checkpoints/seed42/chassis_lstm \
  2>&1 | tee logs/seed42/chassis_lstm.log

# ---- GRU ----
echo ""
echo "############################################################"
echo "###  GRU (seed=$SEED)  ($(date +'%F %T'))"
echo "############################################################"
python -u baselines/run_baselines.py \
  --train_csv "$CSV" \
  --models gru \
  --seed $SEED \
  --ckpt_dir checkpoints/seed42/chassis_gru \
  2>&1 | tee logs/seed42/chassis_gru.log

# ---- SVM + RF ----
echo ""
echo "############################################################"
echo "###  SVM + RF (seed=$SEED)  ($(date +'%F %T'))"
echo "############################################################"
python -u baselines/run_sklearn_baselines.py \
  --train_csv "$CSV" \
  --models svm,rf \
  --seed $SEED \
  --output_dir checkpoints/seed42/chassis_sklearn \
  2>&1 | tee logs/seed42/chassis_sklearn.log

echo ""
echo "############################################################"
echo "###  All baselines done ($(date +'%F %T'))"
echo "############################################################"
