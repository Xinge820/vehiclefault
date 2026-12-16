"""Launch the ten Table 8 trainers in isolated seed directories."""
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

PROJECT = Path(os.environ['PROJECT_ROOT'])
RUN = Path(os.environ['RUN_DIR'])
MAIN = PROJECT/'models/train_scania_survival.py'
BASELINES = PROJECT/'baselines/scania'
TEMP = BASELINES/'exp'
DEVICE = os.getenv('DEVICE','cuda')
SEEDS = (42, 1, 2)
RNN = ('LSTM','GRU')
ATTENTION = ('TimesNet','PatchTST','iTransformer')
CLASSIC = ('CPH','GBSA','RSF','SSVM')
MODELS = ('提出方法', *ATTENTION, *RNN, *CLASSIC)
DATA = PROJECT/'dataset/scania'
TRAIN_INPUT = {'--train_oper':'train_operational_readouts.csv', '--train_tte':'train_tte.csv',
               '--train_spec':'train_specifications.csv'}
EXTRA_INPUT = {f'--{flag}_{opt}':f'{split}_{name}.csv' for flag,split in [('val','validation'),('test','test')]
               for opt,name in [('oper','operational_readouts'),('spec','specifications'),('labels','labels')]}

MAIN_CONFIG = '--epochs 100 --batch_size 64 --lr 1e-4 --weight_decay 1e-2 --num_workers 4 --rformer_win_len 4 --num_surv_bins 50 --train_max_windows 64 --rformer_dim 256 --rformer_head 4 --rformer_layer 2 --bge_hidden 1024 --reprog_heads 4 --reprog_dropout 0.1 --num_experts 3 --moe_hidden 512 --moe_out 256 --moe_layers 2 --moe_dropout 0.2 --lora_r 16 --lora_alpha 128 --router_scale 20 --loss_consistency_weight 1 --loss_feat_align_weight 1 --loss_prob_align_weight 0.5 --teacher_label_smooth 0.1'
TEMP_CONFIG = {
    'TimesNet':'--top_k 5 --num_kernels 6 --d_model 64 --d_ff 128 --e_layers 2 --dropout 0.3 --weight_decay 1e-3 --epochs 100',
    'PatchTST':'--d_model 128 --n_heads 4 --e_layers 2 --d_ff 256 --dropout 0.2 --weight_decay 1e-3 --epochs 120 --patience 10',
    'iTransformer':'--d_model 128 --n_heads 4 --d_ff 256 --pos_weight 0.5 --e_layers 2 --dropout 0.3 --weight_decay 1e-2 --epochs 100'}
CLASS_CONFIG = {
    'CPH':'--run_coxph --coxph_alpha 0.1 --coxph_ties breslow --coxph_n_iter 300',
    'GBSA':'--run_gbsa --gbsa_loss coxph --gbsa_trees 1200 --gbsa_lr 0.03 --gbsa_max_depth 3 --gbsa_subsample 0.8 --gbsa_min_samples_leaf 10 --gbsa_min_samples_split 30 --gbsa_max_features sqrt --gbsa_risk_mode raw',
    'SSVM':'--run_ssvm --ssvm_alpha 0.1 --ssvm_rank_ratio 1.0 --ssvm_max_iter 200 --ssvm_tol 1e-6',
    'RSF':'--run_rsf --rsf_trees 200 --rsf_min_samples_leaf 50 --rsf_min_samples_split 150 --rsf_max_features sqrt --rsf_n_jobs 1'}


def command(model, seed):
    base = RUN/'weights/scania'/model/f'seed{seed}'
    inputs = TRAIN_INPUT if model=='提出方法' else {**TRAIN_INPUT, **EXTRA_INPUT}
    args = [v for k,name in inputs.items() for v in (k,str(DATA/name))] + ['--seed',str(seed)]
    prep = None
    if model=='提出方法':
        entry = MAIN
        ckpt = base/f'scania_seed{seed}.pt'
        prep = base/f'preproc_scania_seed{seed}.pt'
        args += shlex.split(MAIN_CONFIG)+['--bge_model',str(PROJECT/'BAAI__bge-m3_hf'),'--device',DEVICE,
                                         '--save_path',str(ckpt),'--preproc_state_path',str(prep)]
    elif model in ATTENTION:
        entry = TEMP/'run_scania_update.py'
        ckpt,prep = base/'model.pt',base/'scania_preproc_quant_50.pt'
        args += shlex.split(TEMP_CONFIG[model])+['--backbone',model.lower(),'--num_surv_bins','50','--lr','1e-4',
                '--batch_size','64','--rformer_win_len','4','--device',DEVICE,'--save_path',str(ckpt)]
    elif model in RNN:
        entry=TEMP/'run_scania_svm_rnn_baselines_update.py'
        ckpt,prep=base/f'scania_{model.lower()}_survival_baseline_update.pt',base/'scania_preproc_quant_50_svm_rnn.pt'
        args += shlex.split('--num_surv_bins 50 --epochs 100 --batch_size 64 --lr 1e-4 --weight_decay 1e-3 --hidden_dim 128 --rnn_layers 2 --dropout 0.3 --rformer_win_len 4 --reg_weight 0.5 --num_workers 4')
        args += ['--models',model.lower(),'--device',DEVICE,'--output_dir',str(base)]
    else:
        entry=BASELINES/'classical/train.py'
        ckpt=base/('model.'+('coxph' if model=='CPH' else model.lower()))
        args += shlex.split(CLASS_CONFIG[model])+['--num_workers','4','--rformer_win_len','4','--save_path',str(ckpt)]
    return entry,args,ckpt,prep


def launch(model,seed,help_only=False):
    entry,args,ckpt,prep=command(model,seed)
    if model=='提出方法':
        # Keep the checkpoint-compatible model implementation used by downstream.py.
        sys.path.insert(0,str(PROJECT))
    elif model in CLASSIC:
        sys.path.insert(0,str(BASELINES/'classical'))
    else:
        sys.path.insert(0,str(BASELINES))
    sys.argv=[str(entry),*(['--help'] if help_only else args)]
    runpy.run_path(str(entry),run_name='__main__')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='launch':
        launch(sys.argv[2],int(sys.argv[3]),len(sys.argv)>4)
        return
    for p in [BASELINES/'models/TimesNet.py',BASELINES/'models/iTransformer.py',BASELINES/'models/PatchTST.py',*(DATA/n for n in {**TRAIN_INPUT,**EXTRA_INPUT}.values()), PROJECT/'BAAI__bge-m3_hf/pytorch_model.bin']:
        if not p.is_file(): raise FileNotFoundError(p)
    script = str(Path(__file__).resolve())
    check = os.environ.get('CHECK_ONLY')=='1'
    if check:
        for model in ('提出方法','TimesNet','LSTM','RSF'):
            subprocess.run([sys.executable,script,'launch',model,'42','--help'],stdout=subprocess.DEVNULL,check=True)
    for model in MODELS:
        for seed in SEEDS:
            entry,args,ckpt,prep=command(model,seed)
            if not entry.is_file(): raise FileNotFoundError(entry)
            if check:
                continue
            base = ckpt.parent
            base.mkdir(parents=True,exist_ok=False)
            rel = lambda p: str(p.relative_to(RUN/'weights'))
            config=dict(model=model,seed=seed,entry=str(entry),arguments=args,checkpoint=rel(ckpt),
                        preprocessor=rel(prep) if prep else None,split_seed=seed,
                        evaluator='tail' if model in (*ATTENTION,*RNN) else None)
            encoded_config=json.dumps(config,ensure_ascii=False,indent=2)+'\n'
            (base/'config.json').write_text(encoded_config)
            with (base/'training.log').open('w') as log:
                subprocess.run([sys.executable,'-u',script,'launch',model,str(seed)],cwd=base,stdout=log,
                               stderr=subprocess.STDOUT,check=True)
            for p in (ckpt,prep):
                if p is not None and not p.is_file(): raise FileNotFoundError(p)
            (base/'completed.json').write_text(encoded_config)
    print('Scania 表8训练入口及输入已核对（10种模型，3个种子）' if check else 'Scania 表8训练完成')


if __name__=='__main__':
    main()
