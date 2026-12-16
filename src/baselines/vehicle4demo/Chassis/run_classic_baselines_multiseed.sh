#!/bin/bash
# 底盘 5 类分类: LSTM / GRU / SVM / RF 多 seed 实验
# seeds = (42, 1, 2)
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p logs/multiseed checkpoints/multiseed
CSV="../dataset/chassis/brake_system_timeseries_long.csv"
SEEDS=(42 1 2)

for SEED in "${SEEDS[@]}"; do
  echo "############################################################"
  echo "###  Seed $SEED  ($(date +'%F %T'))"
  echo "############################################################"

  # ---- LSTM ----
  echo "[LSTM seed=$SEED] training ..."
  python -u baselines/run_baselines.py \
    --train_csv "$CSV" \
    --models lstm \
    --seed $SEED \
    --ckpt_dir checkpoints/multiseed/chassis_lstm_seed${SEED} \
    > logs/multiseed/chassis_lstm_seed${SEED}.log 2>&1
  echo "    done ($(date +'%H:%M:%S'))"

  # ---- GRU ----
  echo "[GRU seed=$SEED] training ..."
  python -u baselines/run_baselines.py \
    --train_csv "$CSV" \
    --models gru \
    --seed $SEED \
    --ckpt_dir checkpoints/multiseed/chassis_gru_seed${SEED} \
    > logs/multiseed/chassis_gru_seed${SEED}.log 2>&1
  echo "    done ($(date +'%H:%M:%S'))"

  # ---- SVM + RF (sklearn, 单脚本一起跑) ----
  echo "[SVM+RF seed=$SEED] training ..."
  python -u baselines/run_sklearn_baselines.py \
    --train_csv "$CSV" \
    --models svm,rf \
    --seed $SEED \
    --output_dir checkpoints/multiseed/chassis_sklearn_seed${SEED} \
    > logs/multiseed/chassis_sklearn_seed${SEED}.log 2>&1
  echo "    done ($(date +'%H:%M:%S'))"
done

echo ""
echo "############################################################"
echo "###  Aggregating mean ± std across seeds"
echo "############################################################"
python aggregate_classic_baselines.py | tee logs/multiseed/baselines_summary.txt
