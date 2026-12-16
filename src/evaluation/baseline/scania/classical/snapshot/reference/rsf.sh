nohup python -u -m exp.run_scania4ml_update \
 --run_rsf \
 --rsf_trees 200 \
 --rsf_min_samples_leaf 50 \
 --rsf_min_samples_split 150 \
 --rsf_max_features sqrt \
 --rsf_n_jobs -1 \
 --seed 42 \
 --save_path ./checkpoints/rsf_model_tuned_v1 \
 --train_oper      ./data/scania/train_operational_readouts.csv \
 --train_tte       ./data/scania/train_tte.csv \
 --train_spec      ./data/scania/train_specifications.csv \
 --val_oper        ./data/scania/validation_operational_readouts.csv \
 --val_spec        ./data/scania/validation_specifications.csv \
 --val_labels      ./data/scania/validation_labels.csv \
 --test_oper       ./data/scania/test_operational_readouts.csv \
 --test_spec       ./data/scania/test_specifications.csv \
 --test_labels     ./data/scania/test_labels.csv \
 > rsf_tuned_v1_2.log 42>&1 &
