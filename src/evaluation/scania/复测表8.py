"""Re-evaluate the three saved checkpoints on each run's historical internal cohort."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'seed42'))
from downstream import evaluation, load_model, load_preprocessor, vehicles


def evaluate_seed(seed, fixed_split=False):
    evaluation.set_seed(seed)
    prep, edges = load_preprocessor(seed)
    split_seed = 42 if fixed_split else seed
    records = vehicles("train", prep, split_seed)
    data = evaluation.ScaniaInternalSurvDataset(records, prep.label_horizon, prep, 0.0, edges)
    del records
    device = torch.device("cuda")
    model = load_model(device, seed)
    loader = DataLoader(data, batch_size=64, shuffle=False, collate_fn=evaluation.collate_internal_surv)
    out = evaluation.predict_and_eval(model, loader, device, edges, is_internal=True)
    fields = ["c_index", "ibs", "td_auc", "rul_rmse_A", "rul_mae_A", "tte_rmse_A", "tte_mae_A"]
    report = {k:float(out[k]) for k in fields}
    report.update(seed=seed, split_seed=split_seed, vehicles=len(data), events=sum(int(x[3]) for x in data))
    print(seed, report, flush=True)
    filename = "固定划分42.json" if fixed_split and seed != 42 else "表8指标.json"
    dst = HERE/f"seed{seed}"/filename
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-split", action="store_true", help="用相同车辆核对历史三次下游评估")
    args = parser.parse_args()
    for seed in sorted(int(p.parent.name[4:]) for p in HERE.glob('seed*/scania_seed*.pt') if p.is_file()):
        evaluate_seed(seed, args.fixed_split)
