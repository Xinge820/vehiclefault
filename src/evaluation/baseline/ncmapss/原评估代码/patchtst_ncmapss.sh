# run_patchtst_ncmapss_ds02.sh
# PatchTST RUL regression baseline on N-CMAPSS DS02 (unit split fixed in code)

export TOKENIZERS_PARALLELISM=false

python -u -m exp.run_cmapss \
  --h5_path ./data/N-CMAPSS_DS02-006.h5 \
  --backbone patchtst \
  --downsample 10 \
  --win_len 50 \
  --win_stride 10 \
  --patch_len 10 \
  --epochs 80 \
  --batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-2 \
  --d_model 128 \
  --n_heads 4 \
  --e_layers 2 \
  --d_ff 256 \
  --dropout 0.1 \
  --patience 12 \
  --min_delta 0.01 \
  --max_norm 1.0 \
  --num_workers 8 \
  --device cuda \
  --seed 42 \
  --save_path checkpoints/ncmapss_patchtst_baseline.pt \
  2>&1 | tee logs/ncmapss_patchtst_baseline_ds02.log
