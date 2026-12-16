"""Evaluate the January 213-feature Scania survival models on the original holdout."""
import csv
import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "原评估代码"), str(HERE.parents[1])]
from exp.run_scania4ml_update import ScaniaReadoutSnapshotDataset, manual_c_index
from common import DATA, HEADER, compare, rows_to

MODELS = {"gbsa_model_best": "GBSA（213维）", "ssvm_model_best": "SSVM（213维）",
          "rsf_model_paper_best": "RSF（paper，213维）"}


def holdout():
    prep = joblib.load(HERE / "weights/preprocessor.pkl")
    tte = pd.read_csv(DATA / "train_tte.csv")
    spec = pd.read_csv(DATA / "train_specifications.csv")
    path = DATA / "train_operational_readouts.csv"
    present = set(pd.read_csv(path, usecols=["vehicle_id"]).vehicle_id.unique())
    # The historical script first sorted records and then built an int set.
    ids = list({int(v) for v in sorted(present.intersection(tte.vehicle_id))})
    _, held = train_test_split(ids, test_size=0.2, random_state=42)
    frames = (b.loc[b.vehicle_id.isin(held)] for b in pd.read_csv(path, chunksize=60000))
    op = pd.concat(frames, ignore_index=True)
    records = prep.build_vehicle_sequences(op, spec[spec.vehicle_id.isin(held)], tte, mode="train")
    ds = ScaniaReadoutSnapshotDataset(records, seed=43)
    if ds.X.shape != (4710, 213):
        raise ValueError(ds.X.shape)
    return ds


def main():
    ds = holdout()
    rows, details = [], {}
    for key, name in MODELS.items():
        print("Loading", key, flush=True)
        obj = joblib.load(HERE / "weights" / key, mmap_mode="r")
        estimator = obj.model_
        if estimator.n_features_in_ != ds.X.shape[1]:
            raise ValueError(f"{key}: expected {estimator.n_features_in_} features")
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1
        preds = np.concatenate([obj.predict_risk(x) for x in np.array_split(ds.X, 48)])
        if not np.isfinite(preds).all() or np.unique(preds).size <= 1:
            raise ValueError(f"{key} returned invalid or constant risks")
        score = manual_c_index(preds, ds.T, ds.E, seed=42)
        details[key] = dict(seed=getattr(obj, "random_state", None), count=len(preds), features=213,
                            unique_risks=int(np.unique(preds).size), c_index=float(score))
        print(key, details[key], flush=True)
        rows.append(compare(name, "42", "内部验证 20% / 每车随机读数（213维）", len(preds), "C-index", score))
        del obj, estimator
        gc.collect()
    rows_to(HERE / "metrics.csv", HEADER, rows)
    (HERE / "复测结果.json").write_text(json.dumps(details, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
