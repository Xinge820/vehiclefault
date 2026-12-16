"""
Unified SVM/GRU/LSTM baselines for Scania Component X classification.

Protocol:
  - Reuse the repository's Component X feature engineering.
  - Build one deterministic vehicle-level sample from the final fixed window.
  - Train on official train vehicles.
  - Report Accuracy and Macro-F1 on official validation/test labels.

This intentionally avoids the native random truncation / survival-evaluation
paradigm so that all comparison models use the same classification口径.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import preprocess_scania4class as scania_prep


DEFAULT_DATA_DIR = str(REPO_ROOT / "dataset/scania")
TASK_NAME = "Scania Component X"
METRIC_TYPE = "分类指标"
NUM_CLASSES = 5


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


def oper_columns() -> List[str]:
    return [
        scania_prep.VID_COL,
        scania_prep.TIME_COL,
        *scania_prep.HIST_COLS,
        *scania_prep.COUNTER_COLS,
    ]


def spec_columns() -> List[str]:
    return [scania_prep.VID_COL, *scania_prep.SPEC_COLS]


def read_oper_csv(
    path: str,
    vehicle_ids: Optional[Iterable[int]] = None,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    dtype = {
        scania_prep.VID_COL: "int32",
        scania_prep.TIME_COL: "float32",
        **{c: "float32" for c in scania_prep.HIST_COLS},
        **{c: "float32" for c in scania_prep.COUNTER_COLS},
    }
    if vehicle_ids is None:
        return pd.read_csv(path, usecols=oper_columns(), dtype=dtype)

    vids = set(int(v) for v in vehicle_ids)
    parts = []
    for chunk in pd.read_csv(path, usecols=oper_columns(), dtype=dtype, chunksize=chunksize):
        sub = chunk[chunk[scania_prep.VID_COL].isin(vids)]
        if not sub.empty:
            parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=oper_columns())
    return pd.concat(parts, ignore_index=True)


def read_spec_csv(path: str, vehicle_ids: Optional[Iterable[int]] = None) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=spec_columns())
    if vehicle_ids is not None:
        vids = set(int(v) for v in vehicle_ids)
        df = df[df[scania_prep.VID_COL].isin(vids)].copy()
    return df


def read_train_labels(path: str, max_vehicles: Optional[int]) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=[scania_prep.VID_COL, scania_prep.TTE_COL, scania_prep.REPAIR_COL],
    )
    if max_vehicles is not None:
        n_repair = max(1, min(int((df[scania_prep.REPAIR_COL] == 1).sum()), max_vehicles // 2))
        n_normal = max_vehicles - n_repair
        df = pd.concat(
            [
                df[df[scania_prep.REPAIR_COL] == 0].head(n_normal),
                df[df[scania_prep.REPAIR_COL] == 1].head(n_repair),
            ],
            ignore_index=True,
        )
    return df


def read_eval_labels(path: str, max_vehicles: Optional[int]) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=[scania_prep.VID_COL, scania_prep.LABEL_COL])
    if max_vehicles is not None:
        # Keep a small stratified subset for smoke tests when requested.
        per_class = max(1, int(np.ceil(max_vehicles / NUM_CLASSES)))
        df = (
            df.groupby(scania_prep.LABEL_COL, group_keys=False)
            .head(per_class)
            .head(max_vehicles)
            .copy()
        )
    return df


def fixed_final_window(seq: np.ndarray, total_len: int) -> Tuple[np.ndarray, int]:
    """Return the final fixed window, right-padded with zeros for RNN packing."""
    trimmed = seq[-total_len:].astype(np.float32, copy=False)
    length = int(len(trimmed))
    out = np.zeros((total_len, seq.shape[1]), dtype=np.float32)
    out[:length] = trimmed
    return out, length


def vehicle_records_to_arrays(
    records: Sequence[Dict],
    total_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_seq, lengths, labels = [], [], []
    for rec in records:
        seq, length = fixed_final_window(rec["seq"], total_len)
        x_seq.append(seq)
        lengths.append(length)
        labels.append(int(rec["label"][0]))
    return (
        np.stack(x_seq).astype(np.float32),
        np.asarray(lengths, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
    )


def load_split(
    name: str,
    oper_path: str,
    spec_path: str,
    labels: pd.DataFrame,
    preprocessor: scania_prep.ScaniaTransformerPreprocessor,
    max_vehicles: Optional[int],
    label_mode: str,
) -> List[Dict]:
    vehicle_ids = labels[scania_prep.VID_COL].astype(int).tolist() if max_vehicles else None
    print(f"[load/{name}] reading operational readouts from {oper_path}")
    oper = read_oper_csv(oper_path, vehicle_ids=vehicle_ids)
    spec = read_spec_csv(spec_path, vehicle_ids=vehicle_ids)
    print(f"[load/{name}] oper_rows={len(oper)} specs={len(spec)} labels={len(labels)}")
    return preprocessor.build_vehicle_sequences(oper, spec, labels, mode=label_mode)


def load_componentx_task(args: argparse.Namespace) -> Dict[str, object]:
    data_dir = Path(args.data_dir)
    train_oper = str(data_dir / "train_operational_readouts.csv")
    train_spec = str(data_dir / "train_specifications.csv")
    train_tte = str(data_dir / "train_tte.csv")
    val_oper = str(data_dir / "validation_operational_readouts.csv")
    val_spec = str(data_dir / "validation_specifications.csv")
    val_labels = str(data_dir / "validation_labels.csv")
    test_oper = str(data_dir / "test_operational_readouts.csv")
    test_spec = str(data_dir / "test_specifications.csv")
    test_labels = str(data_dir / "test_labels.csv")

    train_label_df = read_train_labels(train_tte, args.max_train_vehicles)
    val_label_df = read_eval_labels(val_labels, args.max_eval_vehicles)
    test_label_df = read_eval_labels(test_labels, args.max_eval_vehicles)

    train_vids = train_label_df[scania_prep.VID_COL].astype(int).tolist()
    print(f"[load/train] reading operational readouts from {train_oper}")
    train_oper_df = read_oper_csv(train_oper, vehicle_ids=train_vids if args.max_train_vehicles else None)
    train_spec_df = read_spec_csv(train_spec, vehicle_ids=train_vids if args.max_train_vehicles else None)
    print(
        f"[load/train] oper_rows={len(train_oper_df)} "
        f"specs={len(train_spec_df)} labels={len(train_label_df)}"
    )

    preprocessor = scania_prep.ScaniaTransformerPreprocessor()
    preprocessor.fit(train_oper_df, train_spec_df)
    train_records = preprocessor.build_vehicle_sequences(
        train_oper_df, train_spec_df, train_label_df, mode="train"
    )
    train_x, train_len, train_y = vehicle_records_to_arrays(
        train_records, preprocessor.total_input_len
    )
    del train_oper_df, train_spec_df, train_records

    val_records = load_split(
        "validation",
        val_oper,
        val_spec,
        val_label_df,
        preprocessor,
        args.max_eval_vehicles,
        label_mode="val",
    )
    val_x, val_len, val_y = vehicle_records_to_arrays(
        val_records, preprocessor.total_input_len
    )
    del val_records

    test_records = load_split(
        "test",
        test_oper,
        test_spec,
        test_label_df,
        preprocessor,
        args.max_eval_vehicles,
        label_mode="test",
    )
    test_x, test_len, test_y = vehicle_records_to_arrays(
        test_records, preprocessor.total_input_len
    )
    del test_records
    print(
        "[componentx] "
        f"train={len(train_y)} validation={len(val_y)} test={len(test_y)} "
        f"seq_len={preprocessor.total_input_len} input_dim={train_x.shape[-1]}"
    )
    return {
        "train_x": train_x,
        "train_len": train_len,
        "train_y": train_y,
        "validation_x": val_x,
        "validation_len": val_len,
        "validation_y": val_y,
        "test_x": test_x,
        "test_len": test_len,
        "test_y": test_y,
        "input_dim": int(train_x.shape[-1]),
        "total_len": int(preprocessor.total_input_len),
        "num_classes": NUM_CLASSES,
    }


def make_svm(args: argparse.Namespace):
    if args.svm_backend == "sgd":
        return make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="hinge",
                alpha=args.svm_alpha,
                class_weight="balanced",
                max_iter=args.svm_max_iter,
                tol=args.svm_tol,
                random_state=args.seed,
                n_jobs=args.svm_jobs,
            ),
        )
    if args.svm_kernel == "linear":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=args.svm_c,
                class_weight="balanced",
                dual=False,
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


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro-F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def run_svm(args: argparse.Namespace, data: Dict[str, object], splits: Sequence[str]) -> Dict[str, Dict[str, float]]:
    stride = max(1, args.svm_downsample)
    train_flat = data["train_x"][:, ::stride].reshape(len(data["train_y"]), -1)
    model = make_svm(args)
    model.fit(train_flat, data["train_y"])
    results = {}
    for split in splits:
        x = data[f"{split}_x"][:, ::stride].reshape(len(data[f"{split}_y"]), -1)
        pred = model.predict(x)
        results[split] = classification_metrics(data[f"{split}_y"], pred)
    return results


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, lengths: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float()
        self.lengths = torch.from_numpy(lengths).long()
        self.y = torch.from_numpy(y.astype(np.int64)).long()

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int):
        return self.x[idx], self.lengths[idx], self.y[idx]


class RNNClassifier(nn.Module):
    def __init__(
        self,
        rnn_type: str,
        input_dim: int,
        num_classes: int,
        hidden: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.rnn = rnn_cls(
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
        lengths_cpu = lengths.clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        _, state = self.rnn(packed)
        h_n = state[0] if self.rnn_type == "lstm" else state
        if self.bidirectional:
            feat = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            feat = h_n[-1]
        return self.head(feat)


def class_weight_sampler(y: np.ndarray) -> WeightedRandomSampler:
    counts = np.bincount(y, minlength=NUM_CLASSES)
    counts[counts == 0] = 1
    weights = 1.0 / counts[y]
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def label_distribution(y: np.ndarray) -> Dict[int, int]:
    counts = np.bincount(y, minlength=NUM_CLASSES)
    return {int(i): int(v) for i, v in enumerate(counts)}


@torch.no_grad()
def evaluate_rnn(
    model: RNNClassifier,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    preds, targets = [], []
    for x, lengths, y in loader:
        logits = model(x.to(device), lengths.to(device))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return classification_metrics(np.concatenate(targets), np.concatenate(preds))


def train_rnn(
    args: argparse.Namespace,
    model_name: str,
    data: Dict[str, object],
    device: torch.device,
    splits: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    train_ds = SequenceDataset(data["train_x"], data["train_len"], data["train_y"])
    val_ds = SequenceDataset(data["validation_x"], data["validation_len"], data["validation_y"])
    use_sampler = args.balance_strategy in {"sampler", "both"}
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=class_weight_sampler(data["train_y"]) if use_sampler else None,
        shuffle=not use_sampler,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = RNNClassifier(
        rnn_type=model_name,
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
    if args.balance_strategy in {"loss", "both"}:
        criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, device=device))
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(
        f"[{model_name}] balance_strategy={args.balance_strategy} "
        f"train_labels={label_distribution(data['train_y'])} "
        f"validation_labels={label_distribution(data['validation_y'])} "
        f"test_labels={label_distribution(data['test_y'])}"
    )

    best_state = None
    best_score = -float("inf")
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

        metrics = evaluate_rnn(model, val_loader, device)
        score = metrics["Macro-F1"]
        print(
            f"[{model_name}] epoch={epoch:03d} loss={total_loss / max(seen, 1):.4f} "
            f"val_acc={metrics['Accuracy']:.4f} val_macro_f1={metrics['Macro-F1']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        ckpt_path = Path(args.out_dir) / f"scania_componentx_{model_name}_best.pt"
        torch.save(best_state, ckpt_path)
        print(f"[{model_name}] saved {ckpt_path}")

    results = {}
    for split in splits:
        ds = SequenceDataset(data[f"{split}_x"], data[f"{split}_len"], data[f"{split}_y"])
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        results[split] = evaluate_rnn(model, loader, device)
    return results


def write_results(
    out_dir: Path,
    results: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name, split_metrics in results.items():
        for split, metrics in split_metrics.items():
            for metric_name in ["Accuracy", "Macro-F1"]:
                rows.append(
                    {
                        "任务": TASK_NAME,
                        "指标类型": METRIC_TYPE,
                        "评估口径": f"official {split} vehicle-level final-window",
                        "对比模型": model_name.upper(),
                        "指标": metric_name,
                        "基线结果": f"{metrics[metric_name]:.4f}",
                    }
                )
    pd.DataFrame(rows).to_csv(out_dir / "comparison_results.csv", index=False)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[done] wrote {out_dir / 'comparison_results.csv'}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--models", default="svm,gru,lstm", help="Comma-separated: svm,gru,lstm")
    parser.add_argument("--report_splits", default="validation,test", help="Comma-separated: validation,test")
    parser.add_argument("--out_dir", default="result/comparison_scania_componentx_unified")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--unidirectional", action="store_true")
    parser.add_argument("--balance_strategy", default="none", choices=["none", "sampler", "loss", "both"])
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--svm_kernel", default="linear", choices=["linear", "rbf", "poly", "sigmoid"])
    parser.add_argument("--svm_backend", default="linearsvc", choices=["linearsvc", "sgd"])
    parser.add_argument("--svm_c", type=float, default=1.0)
    parser.add_argument("--svm_alpha", type=float, default=1e-4)
    parser.add_argument("--svm_tol", type=float, default=1e-3)
    parser.add_argument("--svm_jobs", type=int, default=-1)
    parser.add_argument("--svm_gamma", default="scale")
    parser.add_argument("--svm_max_iter", type=int, default=50000)
    parser.add_argument("--svm_downsample", type=int, default=1)
    parser.add_argument("--max_train_vehicles", type=int, default=None, help="Smoke-test subset only.")
    parser.add_argument("--max_eval_vehicles", type=int, default=None, help="Smoke-test subset only.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = parse_csv_list(args.models)
    splits = parse_csv_list(args.report_splits)
    invalid_models = sorted(set(models) - {"svm", "gru", "lstm"})
    invalid_splits = sorted(set(splits) - {"validation", "test"})
    if invalid_models:
        raise ValueError(f"Unsupported models: {invalid_models}")
    if invalid_splits:
        raise ValueError(f"Unsupported report_splits: {invalid_splits}")

    device = get_device(args.device)
    print(f"[device] {device}")
    data = load_componentx_task(args)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    if "svm" in models:
        results["svm"] = run_svm(args, data, splits)
        print(f"[svm] {results['svm']}")
    for model_name in ["gru", "lstm"]:
        if model_name in models:
            results[model_name] = train_rnn(args, model_name, data, device, splits)
            print(f"[{model_name}] {results[model_name]}")

    write_results(out_dir, results)


if __name__ == "__main__":
    main()
