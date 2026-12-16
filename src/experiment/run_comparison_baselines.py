"""
Run missing comparison baselines for the result table.

Covered rows:
  - chassis classification: SVM, GRU
  - APS classification: SVM, GRU
  - N-CMAPSS RUL regression: GRU

For APS, the table's existing neural baselines come from the legacy baseline
script under src/baselines/aps, which uses 16 input features rather
than the repository APSPreprocessor's 24-feature enhanced representation.  The
default APS feature mode therefore follows that legacy baseline protocol.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import preprocess_aps as aps_prep
from src.data import preprocess_chassis as chassis_prep
from src.data.preprocess_cmapss import TRAIN_UNITS, downsample_seq, preprocess_pipeline


DEFAULT_CHASSIS_CSV = str(REPO_ROOT / "dataset/chassis/brake_system_timeseries_long.csv")
DEFAULT_APS_CSV = str(REPO_ROOT / "dataset/aps/scania_aps_timeseries_long.csv")
DEFAULT_NCMAPSS_H5 = str(REPO_ROOT / "dataset/N_CMAPSS/N-CMAPSS_DS02-006.h5")

APS_LEGACY_SENSOR_COLS = [
    "air_pressure_primary_bar",
    "air_pressure_secondary_bar",
    "pressure_build_rate_bar_s",
    "compressor_load",
    "brake_demand",
    "pressure_fluctuation",
    "pressure_diff_bar",
    "vehicle_speed_m_s",
    "steering_angle_deg",
    "yaw_rate_deg_s",
    "lateral_acc_m_s2",
    "longitudinal_acc_m_s2",
    "suspension_deflection_front_mm",
    "suspension_deflection_rear_mm",
]

APS_LEGACY_LABEL_TO_INT = {
    "normal": 0,
    "leakage_fault": 1,
    "compressor_fault": 2,
    "valve_delay_fault": 3,
    "fluctuation_fault": 4,
    "circuit_imbalance_fault": 5,
}

APS_LEGACY_INPUT_DIM = len(APS_LEGACY_SENSOR_COLS) + 2
APS_LEGACY_TOTAL_INPUT_LEN = 500
APS_LEGACY_PAD_VALUE = -99.0

PROPOSED_METRICS: Dict[str, Dict[str, float]] = {
    "chassis": {"Accuracy": 0.8875, "Macro-F1": 0.8891},
    "aps": {"Accuracy": 0.9117, "Macro-F1": 0.9129},
    "ncmapss": {"RMSE": 21.046, "MAE": 23.584},
}

TASK_LABEL = {
    "chassis": "底盘系统分类",
    "aps": "APS 分类",
    "ncmapss": "N-CMAPSS RUL",
}

METRIC_TYPE = {
    "chassis": "分类指标",
    "aps": "分类指标",
    "ncmapss": "回归指标",
}

EVAL_SCOPE = {
    "chassis": "validation sequences",
    "aps": "validation sequences",
    "ncmapss": "overall/all-windows",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_csv_list(value: str) -> List[str]:
    return [part.strip().lower() for part in value.split(",") if part.strip()]


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def split_sequence_ids(
    df: pd.DataFrame,
    id_col: str,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ids = df[id_col].unique()
    train_ids, val_ids = train_test_split(ids, test_size=test_size, random_state=seed)
    train_df = df[df[id_col].isin(train_ids)].copy()
    val_df = df[df[id_col].isin(val_ids)].copy()
    return train_df, val_df


def left_pad_sequence(seq: np.ndarray, total_len: int, pad_value: float) -> np.ndarray:
    out = np.full((total_len, seq.shape[1]), pad_value, dtype=np.float32)
    if len(seq) >= total_len:
        out[:] = seq[-total_len:]
    else:
        out[-len(seq) :] = seq
    return out


def right_pad_sequence(seq: np.ndarray, total_len: int) -> Tuple[np.ndarray, int]:
    trimmed = seq[-total_len:]
    length = int(len(trimmed))
    out = np.zeros((total_len, seq.shape[1]), dtype=np.float32)
    out[:length] = trimmed
    return out, length


def vehicle_records_to_arrays(
    records: Sequence[Dict],
    total_len: int,
    pad_value: float,
    svm_downsample: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    svm_x, gru_x, lengths, labels = [], [], [], []
    for rec in records:
        seq = rec["seq"].astype(np.float32)
        svm_seq = left_pad_sequence(seq, total_len, pad_value)
        if svm_downsample > 1:
            svm_seq = svm_seq[::svm_downsample]
        gru_seq, length = right_pad_sequence(seq, total_len)
        svm_x.append(svm_seq.reshape(-1))
        gru_x.append(gru_seq)
        lengths.append(length)
        labels.append(int(rec["label_int"]))
    return (
        np.stack(svm_x).astype(np.float32),
        np.stack(gru_x).astype(np.float32),
        np.asarray(lengths, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
    )


def load_aps_legacy_baseline_task(args: argparse.Namespace) -> Dict[str, object]:
    df = pd.read_csv(args.aps_csv)
    train_df, val_df = split_sequence_ids(df, aps_prep.VID_COL, args.test_size, args.seed)

    scaler = StandardScaler()
    scaler.fit(train_df[APS_LEGACY_SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32))

    def build_records(subset: pd.DataFrame) -> List[Dict[str, object]]:
        subset = subset.sort_values([aps_prep.VID_COL, aps_prep.TIME_COL]).reset_index(drop=True)
        sensor_scaled = scaler.transform(
            subset[APS_LEGACY_SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        )
        time_vals = subset[aps_prep.TIME_COL].to_numpy(dtype=np.float32)
        time_np = np.log1p(time_vals).reshape(-1, 1)

        delta_t = np.zeros((len(time_vals), 1), dtype=np.float32)
        if len(time_vals) > 1:
            delta_t[1:, 0] = time_vals[1:] - time_vals[:-1]
            vids = subset[aps_prep.VID_COL].to_numpy()
            new_seq = np.concatenate(([True], vids[1:] != vids[:-1]))
            delta_t[new_seq, 0] = 0.0
        delta_t = np.log1p(np.clip(delta_t, 0.0, None))

        feat_all = np.concatenate([time_np, delta_t, sensor_scaled], axis=1).astype(np.float32)
        records: List[Dict[str, object]] = []
        for _, grp in subset.groupby(aps_prep.VID_COL, sort=False):
            rows = grp.index.to_numpy()
            seq = feat_all[rows]
            label = APS_LEGACY_LABEL_TO_INT.get(str(grp["label"].iloc[0]), 0)
            records.append({"seq": seq, "label_int": label})
        return records

    train_records = build_records(train_df)
    val_records = build_records(val_df)
    train_svm, train_gru, train_len, train_y = vehicle_records_to_arrays(
        train_records, APS_LEGACY_TOTAL_INPUT_LEN, APS_LEGACY_PAD_VALUE, args.svm_downsample
    )
    val_svm, val_gru, val_len, val_y = vehicle_records_to_arrays(
        val_records, APS_LEGACY_TOTAL_INPUT_LEN, APS_LEGACY_PAD_VALUE, args.svm_downsample
    )
    print(
        "[aps] feature_mode=legacy_baseline "
        f"train={len(train_y)} val={len(val_y)} "
        f"seq_len={APS_LEGACY_TOTAL_INPUT_LEN} input_dim={APS_LEGACY_INPUT_DIM}"
    )
    return {
        "train_svm": train_svm,
        "val_svm": val_svm,
        "train_gru": train_gru,
        "val_gru": val_gru,
        "train_len": train_len,
        "val_len": val_len,
        "train_y": train_y,
        "val_y": val_y,
        "input_dim": APS_LEGACY_INPUT_DIM,
        "num_classes": len(APS_LEGACY_LABEL_TO_INT),
    }


def load_classification_task(args: argparse.Namespace, task: str) -> Dict[str, object]:
    if task == "chassis":
        csv_path = args.chassis_csv
        prep_mod = chassis_prep
        preprocessor = chassis_prep.ChassisPreprocessor()
        id_col = chassis_prep.VID_COL
        pad_value = chassis_prep.PAD_VALUE
        num_classes = chassis_prep.NUM_CLASSES
    elif task == "aps":
        if args.aps_feature_mode == "legacy_baseline":
            return load_aps_legacy_baseline_task(args)
        csv_path = args.aps_csv
        prep_mod = aps_prep
        preprocessor = aps_prep.APSPreprocessor()
        id_col = aps_prep.VID_COL
        pad_value = aps_prep.PAD_VALUE
        num_classes = aps_prep.NUM_CLASSES
    else:
        raise ValueError(f"Unsupported classification task: {task}")

    df = pd.read_csv(csv_path)
    train_df, val_df = split_sequence_ids(df, id_col, args.test_size, args.seed)
    preprocessor.fit(train_df)
    train_records = preprocessor.build_vehicle_sequences(train_df, mode="train")
    val_records = preprocessor.build_vehicle_sequences(val_df, mode="val")
    train_svm, train_gru, train_len, train_y = vehicle_records_to_arrays(
        train_records, preprocessor.total_input_len, pad_value, args.svm_downsample
    )
    val_svm, val_gru, val_len, val_y = vehicle_records_to_arrays(
        val_records, preprocessor.total_input_len, pad_value, args.svm_downsample
    )
    print(
        f"[{task}] feature_mode=repo_preprocessor train={len(train_y)} val={len(val_y)} "
        f"seq_len={preprocessor.total_input_len} input_dim={prep_mod.INPUT_DIM}"
    )
    return {
        "train_svm": train_svm,
        "val_svm": val_svm,
        "train_gru": train_gru,
        "val_gru": val_gru,
        "train_len": train_len,
        "val_len": val_len,
        "train_y": train_y,
        "val_y": val_y,
        "input_dim": prep_mod.INPUT_DIM,
        "num_classes": num_classes,
    }


def make_svm(args: argparse.Namespace):
    if args.svm_kernel == "linear":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=args.svm_c,
                class_weight="balanced",
                max_iter=args.svm_max_iter,
                random_state=args.seed,
            ),
        )
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=args.svm_c,
            kernel=args.svm_kernel,
            gamma=args.svm_gamma,
            class_weight="balanced",
            random_state=args.seed,
        ),
    )


def run_svm_baseline(args: argparse.Namespace, data: Dict[str, object]) -> Dict[str, float]:
    model = make_svm(args)
    model.fit(data["train_svm"], data["train_y"])
    pred = model.predict(data["val_svm"])
    return {
        "Accuracy": float(accuracy_score(data["val_y"], pred)),
        "Macro-F1": float(f1_score(data["val_y"], pred, average="macro")),
    }


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, lengths: np.ndarray, y: np.ndarray, regression: bool = False):
        self.x = torch.from_numpy(x).float()
        self.lengths = torch.from_numpy(lengths).long()
        if regression:
            self.y = torch.from_numpy(y.astype(np.float32)).float()
        else:
            self.y = torch.from_numpy(y.astype(np.int64)).long()

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int):
        return self.x[idx], self.lengths[idx], self.y[idx]


class GRUClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        head_in = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        lengths = lengths.clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)
        if self.bidirectional:
            feat = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            feat = h_n[-1]
        return self.head(feat)


def class_weight_sampler(y: np.ndarray) -> WeightedRandomSampler:
    counts = np.bincount(y)
    counts[counts == 0] = 1
    weights = 1.0 / counts[y]
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


@torch.no_grad()
def evaluate_classifier(
    model: GRUClassifier,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    preds, targets = [], []
    for batch_idx, (x, lengths, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        logits = model(x.to(device), lengths.to(device))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    pred_np = np.concatenate(preds)
    target_np = np.concatenate(targets)
    return {
        "Accuracy": float(accuracy_score(target_np, pred_np)),
        "Macro-F1": float(f1_score(target_np, pred_np, average="macro")),
    }


def train_gru_classifier(
    args: argparse.Namespace,
    task: str,
    data: Dict[str, object],
    device: torch.device,
) -> Dict[str, float]:
    train_ds = SequenceDataset(data["train_gru"], data["train_len"], data["train_y"])
    val_ds = SequenceDataset(data["val_gru"], data["val_len"], data["val_y"])
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=class_weight_sampler(data["train_y"]),
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = GRUClassifier(
        input_dim=int(data["input_dim"]),
        num_classes=int(data["num_classes"]),
        hidden=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        bidirectional=not args.unidirectional,
    ).to(device)
    counts = np.bincount(data["train_y"], minlength=int(data["num_classes"])).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(counts) * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_metric = -float("inf")
    best_state = None
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for batch_idx, (x, lengths, y) in enumerate(train_loader):
            if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                break
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            seen += len(y)
        metrics = evaluate_classifier(model, val_loader, device, args.max_eval_batches)
        score = metrics["Macro-F1"]
        print(
            f"[{task}/gru] epoch={epoch:03d} loss={total_loss / max(seen, 1):.4f} "
            f"acc={metrics['Accuracy']:.4f} macro_f1={metrics['Macro-F1']:.4f}"
        )
        if score > best_metric:
            best_metric = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        ckpt_path = Path(args.out_dir) / f"{task}_gru_best.pt"
        torch.save(best_state, ckpt_path)
        print(f"[{task}/gru] saved {ckpt_path}")
    return evaluate_classifier(model, val_loader, device, args.max_eval_batches)


class NCMAPSSWindowDataset(Dataset):
    def __init__(
        self,
        x_seq: Dict[int, np.ndarray],
        y_seq: Dict[int, np.ndarray],
        units: Sequence[int],
        win_len: int,
        stride: int,
        max_windows: Optional[int],
        seed: int,
    ) -> None:
        rows = []
        for unit in units:
            t_len = len(y_seq[int(unit)])
            for end in range(win_len, t_len + 1, stride):
                rows.append((int(unit), end - win_len, end))
        if max_windows is not None and len(rows) > max_windows:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(rows), size=max_windows, replace=False)
            rows = [rows[i] for i in idx]
        self.rows = rows
        self.x_seq = x_seq
        self.y_seq = y_seq

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        unit, start, end = self.rows[idx]
        x = self.x_seq[unit][start:end].astype(np.float32)
        y = np.float32(self.y_seq[unit][end - 1])
        return torch.from_numpy(x), torch.tensor(end - start, dtype=torch.long), torch.tensor(y), unit, end


class GRURegressor(nn.Module):
    def __init__(self, input_dim: int, hidden: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)
        feat = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.head(feat).squeeze(-1)


def nasa_score(errors: np.ndarray) -> Tuple[float, float]:
    e = errors.astype(np.float64)
    score = np.empty_like(e, dtype=np.float64)
    neg = e < 0
    score[neg] = np.exp((-e[neg]) / 13.0) - 1.0
    score[~neg] = np.exp((e[~neg]) / 10.0) - 1.0
    return float(score.sum()), float(score.mean())


def regression_metrics(pred: np.ndarray, y: np.ndarray, prefix: str = "") -> Dict[str, float]:
    err = pred - y
    rmse = float(math.sqrt(np.mean(err ** 2)))
    mae = float(mean_absolute_error(y, pred))
    nasa_sum, nasa_mean = nasa_score(err)
    key = f"{prefix}_" if prefix else ""
    return {
        f"{key}RMSE": rmse,
        f"{key}MAE": mae,
        f"{key}NASA-sum": nasa_sum,
        f"{key}NASA-mean": nasa_mean,
    }


@torch.no_grad()
def evaluate_regressor(
    model: GRURegressor,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int],
) -> Dict[str, float]:
    model.eval()
    preds, targets, units, ends = [], [], [], []
    for batch_idx, (x, lengths, y, unit, end) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        pred = model(x.to(device), lengths.to(device)).cpu().numpy()
        preds.append(pred)
        targets.append(y.numpy())
        units.extend(np.asarray(unit).tolist())
        ends.extend(np.asarray(end).tolist())
    pred_np = np.concatenate(preds)
    target_np = np.concatenate(targets)
    overall_metrics = regression_metrics(pred_np, target_np, prefix="all")

    last_indices = {}
    for i, (unit, end) in enumerate(zip(units, ends)):
        if unit not in last_indices or end > ends[last_indices[unit]]:
            last_indices[unit] = i
    last_idx = np.asarray(list(last_indices.values()), dtype=np.int64)
    last_metrics = regression_metrics(pred_np[last_idx], target_np[last_idx], prefix="last")
    print(
        f"[ncmapss/gru] overall/all-windows RMSE={overall_metrics['all_RMSE']:.4f} "
        f"MAE={overall_metrics['all_MAE']:.4f} "
        f"NASA(sum)={overall_metrics['all_NASA-sum']:.2f}"
    )
    print(
        f"[ncmapss/gru] per-unit/last-window RMSE={last_metrics['last_RMSE']:.4f} "
        f"MAE={last_metrics['last_MAE']:.4f} "
        f"NASA(sum)={last_metrics['last_NASA-sum']:.2f}"
    )
    return {
        "RMSE": overall_metrics["all_RMSE"],
        "MAE": overall_metrics["all_MAE"],
        "NASA-sum": overall_metrics["all_NASA-sum"],
        "NASA-mean": overall_metrics["all_NASA-mean"],
        "last_RMSE": last_metrics["last_RMSE"],
        "last_MAE": last_metrics["last_MAE"],
        "last_NASA-sum": last_metrics["last_NASA-sum"],
        "last_NASA-mean": last_metrics["last_NASA-mean"],
    }


def train_ncmapss_gru(args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    train_units = [2, 5, 10, 16]
    val_units = [18, 20]
    test_units = [11, 14, 15]
    _, feat_cols, x_seq, y_seq, cycle_seq, _, _ = preprocess_pipeline(
        args.ncmapss_h5,
        train_units=TRAIN_UNITS,
        K=args.cmapss_k,
        subsample=args.cmapss_subsample,
    )
    x_ds, y_ds, _ = downsample_seq(x_seq, y_seq, cycle_seq, downsample=args.cmapss_downsample)
    train_ds = NCMAPSSWindowDataset(
        x_ds, y_ds, train_units, args.cmapss_win_len, args.cmapss_stride,
        args.max_windows, args.seed,
    )
    val_ds = NCMAPSSWindowDataset(
        x_ds, y_ds, val_units, args.cmapss_win_len, args.cmapss_stride,
        args.max_val_windows, args.seed,
    )
    test_ds = NCMAPSSWindowDataset(
        x_ds, y_ds, test_units, args.cmapss_win_len, args.cmapss_stride,
        args.max_test_windows, args.seed,
    )
    print(f"[ncmapss] train_windows={len(train_ds)} val_windows={len(val_ds)} test_windows={len(test_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = GRURegressor(len(feat_cols), args.hidden, args.layers, args.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for batch_idx, (x, lengths, y, _, _) in enumerate(train_loader):
            if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                break
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x, lengths)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            seen += len(y)
        val_metrics = evaluate_regressor(model, val_loader, device, args.max_eval_batches)
        print(
            f"[ncmapss/gru] epoch={epoch:03d} loss={total_loss / max(seen, 1):.4f} "
            f"val_rmse={val_metrics['RMSE']:.4f} val_mae={val_metrics['MAE']:.4f}"
        )
        if val_metrics["RMSE"] < best_val:
            best_val = val_metrics["RMSE"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        ckpt_path = Path(args.out_dir) / "ncmapss_gru_best.pt"
        torch.save(best_state, ckpt_path)
        print(f"[ncmapss/gru] saved {ckpt_path}")
    return evaluate_regressor(model, test_loader, device, args.max_eval_batches)


def improvement(task: str, metric: str, baseline: float) -> str:
    proposed = PROPOSED_METRICS[task][metric]
    if task == "ncmapss":
        gain = (baseline - proposed) / baseline * 100.0
        if gain >= 0:
            return f"↓{gain:.2f}%"
        return f"↑{abs(gain):.2f}%"
    return f"+{(proposed - baseline) / baseline * 100:.2f}%"


def append_rows(rows: List[Dict[str, object]], task: str, model: str, metrics: Dict[str, float]) -> None:
    for metric, proposed in PROPOSED_METRICS[task].items():
        baseline = metrics[metric]
        rows.append(
            {
                "task": TASK_LABEL[task],
                "metric_type": METRIC_TYPE[task],
                "eval_scope": EVAL_SCOPE[task],
                "baseline_model": model.upper() if model in {"svm", "gru"} else model,
                "metric": metric,
                "baseline": f"{baseline:.4f}" if task != "ncmapss" else f"{baseline:.3f}",
                "proposed": f"{proposed:.4f}" if task != "ncmapss" else f"{proposed:.3f}",
                "improvement": improvement(task, metric, baseline),
            }
        )


def write_results(out_dir: Path, rows: List[Dict[str, object]]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "comparison_results.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "metric_type",
                "eval_scope",
                "baseline_model",
                "metric",
                "baseline",
                "proposed",
                "improvement",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[results] wrote {path}")
    return path


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device(args.device)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    tasks = ["chassis", "aps", "ncmapss"] if args.task == "all" else [args.task]
    models = parse_csv_list(args.models)
    rows: List[Dict[str, object]] = []

    for task in tasks:
        if task in {"chassis", "aps"}:
            data = load_classification_task(args, task)
            if "svm" in models:
                metrics = run_svm_baseline(args, data)
                print(f"[{task}/svm] {metrics}")
                append_rows(rows, task, "svm", metrics)
            if "gru" in models:
                metrics = train_gru_classifier(args, task, data, device)
                print(f"[{task}/gru] best {metrics}")
                append_rows(rows, task, "gru", metrics)
        elif task == "ncmapss":
            if "gru" not in models:
                print("[ncmapss] only GRU is implemented for this table row; skipping")
                continue
            metrics = train_ncmapss_gru(args, device)
            print(f"[ncmapss/gru] test {metrics}")
            append_rows(rows, task, "gru", metrics)
        else:
            raise ValueError(f"Unknown task: {task}")

    if rows:
        write_results(Path(args.out_dir), rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["chassis", "aps", "ncmapss", "all"], default="all")
    parser.add_argument("--models", default="svm,gru", help="Comma-separated: svm,gru")
    parser.add_argument("--chassis_csv", default=DEFAULT_CHASSIS_CSV)
    parser.add_argument("--aps_csv", default=DEFAULT_APS_CSV)
    parser.add_argument(
        "--aps_feature_mode",
        choices=["legacy_baseline", "repo_preprocessor"],
        default="legacy_baseline",
        help="legacy_baseline matches src/baselines/aps/run_baselines.py INPUT_DIM=16.",
    )
    parser.add_argument("--ncmapss_h5", default=DEFAULT_NCMAPSS_H5)
    parser.add_argument("--out_dir", default="result/comparison_baselines")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--svm_kernel", choices=["linear", "rbf", "poly", "sigmoid"], default="linear")
    parser.add_argument("--svm_c", type=float, default=1.0)
    parser.add_argument("--svm_gamma", default="scale")
    parser.add_argument("--svm_max_iter", type=int, default=10000)
    parser.add_argument("--svm_downsample", type=int, default=1)

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--unidirectional", action="store_true")

    parser.add_argument("--cmapss_k", type=int, default=20)
    parser.add_argument("--cmapss_subsample", type=int, default=300000)
    parser.add_argument("--cmapss_downsample", type=int, default=10)
    parser.add_argument("--cmapss_win_len", type=int, default=50)
    parser.add_argument("--cmapss_stride", type=int, default=1)
    parser.add_argument("--max_windows", type=int, default=None)
    parser.add_argument("--max_val_windows", type=int, default=None)
    parser.add_argument("--max_test_windows", type=int, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
