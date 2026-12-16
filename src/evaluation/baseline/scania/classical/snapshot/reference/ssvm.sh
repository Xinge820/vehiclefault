nohup python -u -m exp.run_scania4ml_update\
 --run_ssvm \
 --ssvm_alpha 0.1 \
 --ssvm_rank_ratio 1.0 \
 --ssvm_max_iter 200 \
 --ssvm_tol 1e-6 \
 --seed 42 \
 --save_path ./checkpoints/ssvm_model_best \
 --train_oper      ./data/scania/train_operational_readouts.csv \
 --train_tte       ./data/scania/train_tte.csv \
 --train_spec      ./data/scania/train_specifications.csv \
 --val_oper        ./data/scania/validation_operational_readouts.csv \
 --val_spec        ./data/scania/validation_specifications.csv \
 --val_labels      ./data/scania/validation_labels.csv \
 --test_oper       ./data/scania/test_operational_readouts.csv \
 --test_spec       ./data/scania/test_specifications.csv \
 --test_labels     ./data/scania/test_labels.csv \
 > ssvm_best_42.log 2>&1 &
