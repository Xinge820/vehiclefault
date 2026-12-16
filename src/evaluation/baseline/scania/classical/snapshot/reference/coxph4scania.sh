nohup python -u -m exp.run_scania4ml_update \
  --run_coxph \
  --coxph_alpha 0.1 \
  --coxph_ties breslow \
  --coxph_n_iter 300 \
  --seed 1 \
  --num_workers 4 \
  --rformer_win_len 4 \
  --save_path ./checkpoints/coxph_scania.pt \
  --train_oper  ./data/scania/train_operational_readouts.csv \
  --train_tte   ./data/scania/train_tte.csv \
  --train_spec  ./data/scania/train_specifications.csv \
  --val_oper    ./data/scania/validation_operational_readouts.csv \
  --val_spec    ./data/scania/validation_specifications.csv \
  --val_labels  ./data/scania/validation_labels.csv \
  --test_oper   ./data/scania/test_operational_readouts.csv \
  --test_spec   ./data/scania/test_specifications.csv \
  --test_labels ./data/scania/test_labels.csv \
  > coxph_scania_1.log 2>&1 &
