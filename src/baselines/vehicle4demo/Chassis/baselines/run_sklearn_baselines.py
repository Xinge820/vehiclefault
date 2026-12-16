"""
底盘 5 类分类 — SVM / RF 基线 (sklearn).

Pipeline:
  1. 加载 brake_system_timeseries_long.csv, 按 sequence_id 分组得到 (X_seq, y)
  2. 对每个 sequence 抽取时序统计特征 (mean/std/min/max/p25/p50/p75/range, last - first)
  3. 在统计特征空间训练 LinearSVC / RandomForestClassifier
  4. 输出 Accuracy / F1 Macro / Precision / Recall

多 seed: 通过 --seed 控制 train/test split + 模型随机性.
"""
from __future__ import annotations
import argparse, os, random, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score,
                             classification_report, confusion_matrix)

# ────────────────────────────────────────────────────────
# Constants — 与 run_baselines.py 对齐
# ────────────────────────────────────────────────────────
VID_COL  = "sequence_id"
TIME_COL = "time_s"
LABEL_COL = "label"
SENSOR_COLS = [
    "speed_m_s","steering_angle_deg","yaw_rate_deg_s",
    "acc_x_m_s2","acc_y_m_s2","acc_z_m_s2",
    "brake_pressure","bearing_vibration",
    "deflection_front_mm","deflection_rear_mm",
]
CLASSES = ["normal","steering_fault","bearing_fault","suspension_fault","brake_fault"]
LABEL2IDX = {c:i for i,c in enumerate(CLASSES)}


def set_seed(s: int):
    random.seed(s); np.random.seed(s)


def load_sequences(csv_path: str):
    df = pd.read_csv(csv_path)
    print(f"[Data] Loaded {csv_path}: {len(df)} rows")
    # 按 sequence_id 聚合: 取每条序列的传感器矩阵 + label
    grouped = df.groupby(VID_COL, sort=True)
    X_list, y_list, vid_list = [], [], []
    for vid, g in grouped:
        g = g.sort_values(TIME_COL)
        X = g[SENSOR_COLS].to_numpy(dtype=np.float32)
        lbl = g[LABEL_COL].iloc[0]
        if lbl not in LABEL2IDX: continue
        X_list.append(X)
        y_list.append(LABEL2IDX[lbl])
        vid_list.append(int(vid))
    print(f"[Data] {len(X_list)} sequences, lengths in [{min(len(x) for x in X_list)}, {max(len(x) for x in X_list)}]")
    return X_list, np.asarray(y_list, dtype=np.int64), np.asarray(vid_list)


def extract_features(seq_list, mode: str = "raw_flatten"):
    """
    支持 3 种 feature 抽取方式:
      - raw_flatten: 直接把 (T, C) 序列展平成 (T*C,) 向量 [默认, 论文 baseline 标准做法]
      - snapshot:    只取最后一帧 (C,)
      - stats_full:  9 个统计量 × C → (9C,) 工程化特征
    """
    feats = []
    mode = mode.lower()
    for X in seq_list:
        if mode == "raw_flatten":
            feats.append(X.reshape(-1).astype(np.float32))
        elif mode == "snapshot":
            feats.append(X[-1].astype(np.float32))
        elif mode == "stats_full":
            m  = X.mean(axis=0)
            s  = X.std(axis=0)
            mn = X.min(axis=0)
            mx = X.max(axis=0)
            p25 = np.percentile(X, 25, axis=0)
            p50 = np.percentile(X, 50, axis=0)
            p75 = np.percentile(X, 75, axis=0)
            rng = mx - mn
            delta = X[-1] - X[0]
            feats.append(np.concatenate([m, s, mn, mx, p25, p50, p75, rng, delta]))
        else:
            raise ValueError(f"Unknown feature_mode: {mode}")
    return np.asarray(feats, dtype=np.float32)


def split_by_vid(X_list, y, vid_list, test_size: float, seed: int):
    """按 sequence_id 划分, 保持类别分层."""
    idx = np.arange(len(vid_list))
    idx_tr, idx_va = train_test_split(idx, test_size=test_size,
                                      random_state=seed, stratify=y)
    Xtr = [X_list[i] for i in idx_tr]; ytr = y[idx_tr]
    Xva = [X_list[i] for i in idx_va]; yva = y[idx_va]
    return Xtr, ytr, Xva, yva


def evaluate(name: str, model, Xtr_feat, ytr, Xva_feat, yva, classes):
    t0 = time.time()
    model.fit(Xtr_feat, ytr)
    fit_t = time.time() - t0
    y_pred = model.predict(Xva_feat)

    acc = accuracy_score(yva, y_pred)
    f1m = f1_score(yva, y_pred, average="macro")
    prec_m = precision_score(yva, y_pred, average="macro", zero_division=0)
    rec_m  = recall_score(yva, y_pred, average="macro", zero_division=0)
    print(f"\n[{name}] (fit {fit_t:.1f}s)")
    print(f"  > Accuracy : {acc:.4f}")
    print(f"  > F1 Macro : {f1m:.4f}")
    print(f"  > Precision: {prec_m:.4f}")
    print(f"  > Recall   : {rec_m:.4f}")
    cm = confusion_matrix(yva, y_pred, labels=list(range(len(classes))))
    print(f"  > Confusion matrix:\n{cm}")
    return {"name":name, "accuracy":float(acc), "f1_macro":float(f1m),
            "precision_macro":float(prec_m), "recall_macro":float(rec_m)}


def main(args):
    set_seed(args.seed)
    X_list, y, vid = load_sequences(args.train_csv)

    Xtr_seq, ytr, Xva_seq, yva = split_by_vid(X_list, y, vid, args.test_size, args.seed)
    print(f"[Split] train={len(Xtr_seq)}, val={len(Xva_seq)} (seed={args.seed})")

    print(f"[Feat] Extracting features (mode={args.feature_mode}) ...")
    Xtr = extract_features(Xtr_seq, mode=args.feature_mode)
    Xva = extract_features(Xva_seq, mode=args.feature_mode)
    print(f"[Feat] train feats {Xtr.shape}, val feats {Xva.shape}")

    models_to_run = [m.strip().lower() for m in args.models.split(",")]
    results = []

    if "svm" in models_to_run:
        svm = make_pipeline(
            StandardScaler(),
            LinearSVC(C=args.svm_c, class_weight="balanced",
                      max_iter=args.svm_max_iter, random_state=args.seed),
        )
        results.append(evaluate("SVM (LinearSVC)", svm, Xtr, ytr, Xva, yva, CLASSES))

    if "rf" in models_to_run or "randomforest" in models_to_run:
        rf = RandomForestClassifier(
            n_estimators=args.rf_trees,
            min_samples_leaf=args.rf_min_samples_leaf,
            max_features=args.rf_max_features,
            class_weight="balanced",
            random_state=args.seed,
            n_jobs=-1,
        )
        results.append(evaluate("RF (RandomForest)", rf, Xtr, ytr, Xva, yva, CLASSES))

    # Save
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"results_seed{args.seed}.json", "w") as f:
        json.dump({"seed": args.seed, "results": results}, f, indent=2)
    print(f"\n[Save] {out_dir / f'results_seed{args.seed}.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default="./dataset/chassis/brake_system_timeseries_long.csv")
    p.add_argument("--models", type=str, default="svm,rf",
                   help="comma-separated: svm,rf")
    p.add_argument("--output_dir", default="checkpoints/chassis_sklearn_baselines")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--feature_mode", type=str, default="raw_flatten",
                   choices=["raw_flatten", "snapshot", "stats_full"],
                   help="特征模式: raw_flatten (默认, 标准 baseline) / snapshot / stats_full")

    # SVM
    p.add_argument("--svm_c", type=float, default=1.0)
    p.add_argument("--svm_max_iter", type=int, default=5000)

    # RF
    p.add_argument("--rf_trees", type=int, default=500)
    p.add_argument("--rf_min_samples_leaf", type=int, default=2)
    p.add_argument("--rf_max_features", type=str, default="sqrt")

    args = p.parse_args()
    main(args)
