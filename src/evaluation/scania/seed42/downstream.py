"""Evaluate the archived Scania seed 42 checkpoint using the May 2026 splits."""
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "dataset" / "scania"
sys.path.insert(0, str(ROOT))
import eval4downstream as evaluation

COST = np.array([[0, 7, 8, 9, 10], [200, 0, 7, 8, 9], [300, 200, 0, 7, 8],
                 [400, 300, 200, 0, 7], [500, 400, 300, 200, 0]])


def load_preprocessor(seed=42):
    state = torch.load(HERE.parent / f"seed{seed}" / f"preproc_scania_seed{seed}.pt", map_location="cpu", weights_only=False)
    prep = evaluation.ScaniaTransformerPreprocessor(
        patch_len=state["patch_len"], stride=state["stride"], max_patches=state["train_max_windows"]
    )
    prep.diff_scaler = state["diff_scaler"]
    prep.spec_vocab = state["spec_vocab"]
    prep.spec_num_classes = state["spec_num_classes"]
    prep.is_fitted = True
    prep.label_horizon = evaluation.saved_horizon(state, state["bin_edges"])
    return prep, state["bin_edges"]


def load_model(device, seed=42):
    state = torch.load(HERE.parent / f"seed{seed}" / f"scania_seed{seed}.pt", map_location="cpu", weights_only=True, mmap=True)
    bge = SimpleNamespace(model=str(ROOT / "BAAI__bge-m3_hf"), pooling="cls", max_len=256,
                          reprog_heads=4, reprog_dropout=0.1, router_scale=20.0, num_experts=3)
    prep_state = torch.load(HERE.parent / f"seed{seed}" / f"preproc_scania_seed{seed}.pt", map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(task="survival", num_surv_bins=len(prep_state["bin_edges"]) - 1,
                          patch_len=prep_state["patch_len"], input_channels=prep_state["input_dim"],
                          d_model=256, nhead=4, num_layers=2, bge_cfg=bge,
                          moe_hidden=512, moe_out=256, moe_layers=2, moe_dropout=0.2,
                          lora_r=16, lora_alpha=128, num_experts=3)
    model = evaluation.ScaniaFaultModel(cfg)
    model.load_state_dict(state, strict=True)
    print(f"Strict checkpoint load passed ({len(state)} state entries)", flush=True)
    return model.to(device).eval()


def vehicles(split, prep, seed=42):
    labels = pd.read_csv(DATA / ("train_tte.csv" if split == "train" else f"{split}_labels.csv"))
    spec = pd.read_csv(DATA / f"{split}_specifications.csv")
    op_path = DATA / f"{split}_operational_readouts.csv"
    if split == "train":
        # Historical evaluation sorted the available vehicle IDs and held out a random 20%.
        # Select rows before feature construction; rolling features only span one vehicle.
        existing = set(pd.read_csv(op_path, usecols=["vehicle_id"]).vehicle_id.unique())
        ids = sorted(existing.intersection(labels.vehicle_id))
        _, selected = train_test_split(ids, test_size=0.2, random_state=seed)
        chunks = pd.read_csv(op_path, chunksize=100_000)
        op = pd.concat([c[c.vehicle_id.isin(selected)] for c in chunks], ignore_index=True)
        spec = spec[spec.vehicle_id.isin(selected)]
        labels = labels[labels.vehicle_id.isin(selected)]
        return prep.build_vehicle_sequences(op, spec, labels, mode="train")
    return prep.build_vehicle_sequences(pd.read_csv(op_path), spec, labels, mode="val")


def main():
    evaluation.set_seed(42)
    device = torch.device("cuda")
    model = load_model(device)
    prep, edges = load_preprocessor()
    metrics = {}
    for split, key in [("validation", "official_val"), ("test", "official_test"), ("train", "internal_val")]:
        records = vehicles(split, prep)
        if split == "train":
            ds = evaluation.ScaniaInternalSurvDataset(records, prep.label_horizon, prep, 0.0, edges)
            collate = evaluation.collate_internal_surv
        else:
            ds = evaluation.ScaniaEvalDataset(records, prep, 0.0)
            collate = evaluation.collate_eval
        del records
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
        out = evaluation.predict_and_eval(model, loader, device, edges, is_internal=split == "train")
        if split == "train":
            keys = ["c_index", "ibs", "td_auc", "tte_rmse_A", "tte_mae_A", "rul_rmse_A", "rul_mae_A"]
            results = {k.lower(): float(out[k]) for k in keys}
            results["events"] = sum(int(sample[3]) for sample in ds)
        else:
            yhat = evaluation.map_RUL_to_classes(out["rul"])
            result = evaluation.compute_scania_metrics(out["true"], yhat, COST)
            results = {"avg_cost": float(result["avg_cost"]), "f1_macro": float(result["f1_macro"]),
                       "router": np.bincount(out["router"], minlength=3).tolist(),
                       "alpha_mean": float(np.mean(out["alpha"]))}
        metrics[key] = {"n": len(ds), **results}
        print(key, metrics[key], flush=True)
        del loader, ds, out
        gc.collect()
    report = {"seed": 42, "checkpoint_state_entries": len(model.state_dict()), "metrics": metrics}
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (HERE / "downstream.json.tmp").write_text(encoded, encoding="utf-8")
    (HERE / "downstream.json.tmp").replace(HERE / "downstream.json")


if __name__ == "__main__":
    main()
