"""Replay the historical seed-42 checkpoint-selection validation, without training."""
import argparse
import json
from pathlib import Path
import runpy
import sys

import torch
from torch.utils.data import DataLoader

from downstream import load_model, load_preprocessor, vehicles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY_TRAIN = ROOT / "models/train_scania_survival.py"


def validation_loader(legacy):
    preprocessor, edges = load_preprocessor()
    records = vehicles("train", preprocessor)
    if len(records) != 4710:
        raise ValueError("The input data do not match the historical selection cohort.")
    state = torch.load(HERE / "preproc_scania_seed42.pt", weights_only=False, map_location="cpu")
    dataset = legacy["ScaniaSurvivalDataset"](
        records, preprocessor, edges, mode="val", T_max=state["global_T_max"],
    )
    return DataLoader(dataset, batch_size=64, collate_fn=legacy["transformer_collate_fn_surv"])


@torch.no_grad()
def main(device):
    # The archived evaluator defines the primary risk formula and loss reduction.
    # Import paths are restored after reading it; the strict checkpoint loader uses the merged model.
    paths = sys.path.copy()
    try:
        legacy = runpy.run_path(str(LEGACY_TRAIN))
    finally:
        sys.path[:] = paths
    legacy["set_seed"](42)
    loader = validation_loader(legacy)
    model = load_model(device)
    nll, c_index = legacy["evaluate_survival_metrics"](model, loader, device, mode="Val")
    events = sum(int(item[3]) for item in loader.dataset)
    result = {
        "seed": 42, "vehicles": len(loader.dataset), "events": events,
        "c_index_sample": 3000, "batch_size": 64, "historical_best_epoch": 18,
        "primary_evaluator": str(LEGACY_TRAIN.relative_to(ROOT)),
        "metrics": {"nll": nll, "c_index": c_index},
        "reference": {"nll": 0.9727, "c_index": 0.9559},
    }
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    pending = HERE / "training_validation.json.tmp"
    pending.write_text(text + "\n", encoding="utf-8")
    pending.replace(HERE / "training_validation.json")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    main(torch.device(parser.parse_args().device))
