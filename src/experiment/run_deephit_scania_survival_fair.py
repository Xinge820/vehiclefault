#!/usr/bin/env python3
"""Fair DeepHit baseline for the Scania survival task.

This script keeps the evaluation protocol aligned with run_scania_sur.py and
eval4downstream.py:

  - vehicle-level stratified train / selection-val / survival-test split;
  - preprocessor fitted only on the train vehicle split;
  - quantile survival bins computed from train failures;
  - one vehicle-level sample per vehicle on the held-out survival-test split;
  - C-index, IBS, TD-AUC, TTE/RUL RMSE/MAE on the same survival grid.

Only the model family changes to pycox DeepHitSingle.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

# scipy >= 1.11 renamed simps -> simpson; pycox still imports simps in some envs.
import scipy.integrate as _sci_int

if not hasattr(_sci_int, "simps") and hasattr(_sci_int, "simpson"):
    _sci_int.simps = _sci_int.simpson

from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor
from src.scania_split import filter_vids, split_scania_vids


DEFAULT_DATA_DIR = str(ROOT / "dataset" / "scania")
TASK_NAME = "Scania Component X"
METRIC_TYPE = "生存分析指标"
EVAL_PROTOCOL = "fair survival-test; vehicle-level; shared split/bin_edges/eval metrics"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        try:
            torch.empty(1, device=device)
        except RuntimeError as exc:
            print(f"[Device] CUDA unavailable, fallback to CPU: {exc}")
            device = torch.device("cpu")
    return device


def read_train_csvs(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_oper = data_dir / "train_operational_readouts.csv"
    train_tte = data_dir / "train_tte.csv"
    train_spec = data_dir / "train_specifications.csv"
    print(f"[Data] train_oper={train_oper}")
    print(f"[Data] train_tte={train_tte}")
    print(f"[Data] train_spec={train_spec}")
    return pd.read_csv(train_oper), pd.read_csv(train_tte), pd.read_csv(train_spec)


def restore_preprocessor_from_state(
    state_path: Optional[str],
    patch_len: int,
    train_max_windows: int,
) -> Tuple[Optional[ScaniaTransformerPreprocessor], Optional[np.ndarray]]:
    if not state_path:
        return None, None
    path = Path(state_path)
    if not path.exists():
        print(f"[Preproc] state not found, will fit from train split: {path}")
        return None, None

    print(f"[Preproc] loading state from {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=patch_len,
        stride=patch_len,
        max_patches=train_max_windows,
    )
    if "diff_scaler" in state:
        preprocessor.diff_scaler = state["diff_scaler"]
    elif "scaler" in state:
        preprocessor.diff_scaler = state["scaler"]
    elif "diff_scaler_mean" in state:
        preprocessor.diff_scaler.mean_ = state["diff_scaler_mean"]
        preprocessor.diff_scaler.scale_ = state["diff_scaler_scale"]
    else:
        raise KeyError(f"No scaler found in {path}")

    preprocessor.spec_vocab = state.get("spec_vocab", {}) or {}
    spec_num_classes = state.get("spec_num_classes", None)
    if spec_num_classes:
        preprocessor.spec_num_classes = spec_num_classes
    else:
        preprocessor.spec_num_classes = {c: len(v) for c, v in preprocessor.spec_vocab.items()}
    preprocessor.is_fitted = True

    bin_edges = state.get("bin_edges", state.get("global_bin_edges", None))
    if bin_edges is not None:
        bin_edges = np.asarray(bin_edges, dtype=np.float64)
    return preprocessor, bin_edges


def compute_bin_edges(vehicles: Sequence[Dict], num_surv_bins: int) -> np.ndarray:
    times = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in vehicles]
    global_t_max = max(times) if times else 100.0
    failure_times = [float(v["tte"]) for v in vehicles if int(v.get("repair_flag", 0)) == 1]
    if len(failure_times) < 10:
        print("[Bins] not enough failure samples, using linspace")
        bin_edges = np.linspace(0.0, global_t_max, num_surv_bins + 1)
    else:
        q_steps = np.linspace(0.0, 100.0, num_surv_bins + 1)
        bin_edges = np.percentile(failure_times, q_steps)
    bin_edges[0] = 0.0
    bin_edges[-1] = max(float(bin_edges[-1]), float(global_t_max)) + 1e-3
    bin_edges = np.unique(bin_edges.astype(np.float64))
    bin_edges.sort()
    print(f"[Bins] requested={num_surv_bins} actual={len(bin_edges) - 1} T_max={bin_edges[-1]:.3f}")
    return bin_edges


def save_preprocessor_state(
    path: Optional[str],
    preprocessor: ScaniaTransformerPreprocessor,
    bin_edges: np.ndarray,
    args: argparse.Namespace,
    split,
) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "bin_edges": bin_edges,
        "global_bin_edges": bin_edges,
        "num_surv_bins": int(len(bin_edges) - 1),
        "global_T_max": float(bin_edges[-1]),
        "T_max": float(bin_edges[-1]),
        "diff_scaler": preprocessor.diff_scaler,
        "scaler": preprocessor.diff_scaler,
        "spec_vocab": getattr(preprocessor, "spec_vocab", None),
        "spec_num_classes": getattr(preprocessor, "spec_num_classes", None),
        "patch_len": int(args.rformer_win_len),
        "stride": int(args.rformer_win_len),
        "train_max_windows": int(args.train_max_windows),
        "split_seed": int(args.split_seed),
        "selection_val_ratio": float(args.selection_val_ratio),
        "survival_test_ratio": float(args.survival_test_ratio),
        "train_vids": sorted(split.train),
        "selection_val_vids": sorted(split.selection_val),
        "survival_test_vids": sorted(split.survival_test),
    }
    if hasattr(preprocessor.diff_scaler, "mean_") and hasattr(preprocessor.diff_scaler, "scale_"):
        state["diff_scaler_mean"] = np.asarray(preprocessor.diff_scaler.mean_)
        state["diff_scaler_scale"] = np.asarray(preprocessor.diff_scaler.scale_)
    torch.save(state, out)
    print(f"[Preproc] saved state to {out}")


def load_vehicle_splits(args: argparse.Namespace):
    df_oper, df_tte, df_spec = read_train_csvs(Path(args.data_dir))
    split = split_scania_vids(
        df_tte,
        seed=args.split_seed,
        selection_val_ratio=args.selection_val_ratio,
        survival_test_ratio=args.survival_test_ratio,
    )
    print(
        "[Split] vehicle-level stratified: "
        f"train={len(split.train)}, selection-val={len(split.selection_val)}, "
        f"survival-test={len(split.survival_test)}"
    )

    preprocessor, bin_edges = restore_preprocessor_from_state(
        args.preproc_state,
        patch_len=args.rformer_win_len,
        train_max_windows=args.train_max_windows,
    )
    if preprocessor is None:
        preprocessor = ScaniaTransformerPreprocessor(
            patch_len=args.rformer_win_len,
            stride=args.rformer_win_len,
            max_patches=args.train_max_windows,
        )
        preprocessor.fit(filter_vids(df_oper, split.train), filter_vids(df_spec, split.train))

    vehicles = preprocessor.build_vehicle_sequences(df_oper, df_spec, df_tte, mode="train")
    v_train = [v for v in vehicles if int(v.get("vid", 0)) in split.train]
    v_selection = [v for v in vehicles if int(v.get("vid", 0)) in split.selection_val]
    v_test = [v for v in vehicles if int(v.get("vid", 0)) in split.survival_test]

    if bin_edges is None:
        bin_edges = compute_bin_edges(v_train, args.num_surv_bins)
    else:
        print(f"[Bins] restored actual={len(bin_edges) - 1} T_max={float(bin_edges[-1]):.3f}")
    save_preprocessor_state(args.preproc_state_out, preprocessor, bin_edges, args, split)
    return v_train, v_selection, v_test, preprocessor, bin_edges, split


def vehicle_features(
    vehicles: Sequence[Dict],
    preprocessor: ScaniaTransformerPreprocessor,
    bin_edges: np.ndarray,
    feature_mode: str,
) -> Dict[str, np.ndarray]:
    x_list, time_list, event_list, vid_list, last_ts_list = [], [], [], [], []
    t_max = float(bin_edges[-1])
    for vehicle in vehicles:
        seq = vehicle["seq"]
        if len(seq) == 0:
            continue
        time_raw = np.asarray(vehicle.get("time_raw", []), dtype=np.float64)
        t_obs = float(time_raw[-1]) if len(time_raw) else float(len(seq))
        event = int(vehicle.get("repair_flag", 0))
        y_time = float(vehicle.get("tte", t_obs))
        y_time = max(1e-5, min(y_time, t_max))

        if feature_mode == "last_tab":
            x = seq[-1].astype(np.float32, copy=False)
        elif feature_mode == "window_flat":
            patches, _ = preprocessor.build_patches(seq)
            x = patches.astype(np.float32, copy=False).reshape(-1)
        else:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")

        x_list.append(x)
        time_list.append(y_time)
        event_list.append(event)
        vid_list.append(int(vehicle.get("vid", 0)))
        last_ts_list.append(t_obs)

    return {
        "x": np.stack(x_list).astype(np.float32),
        "time": np.asarray(time_list, dtype=np.float64),
        "event": np.asarray(event_list, dtype=np.float32),
        "vid": np.asarray(vid_list, dtype=np.int64),
        "last_ts": np.asarray(last_ts_list, dtype=np.float64),
    }


def concordance_index_fast(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    try:
        from sksurv.metrics import concordance_index_censored

        return float(concordance_index_censored(event.astype(bool), time, risk)[0])
    except Exception:
        risk = np.asarray(risk)
        time = np.asarray(time)
        event = np.asarray(event)
        num, den = 0.0, 0.0
        for i in range(len(risk)):
            if event[i] != 1:
                continue
            valid = time > time[i]
            den += float(valid.sum())
            num += float(((risk[i] > risk) & valid).sum())
            num += 0.5 * float(((risk[i] == risk) & valid).sum())
        return num / den if den else 0.5


def _km_fit(times: np.ndarray, events: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(times)
    t, e = times[order], events[order]
    uniq = np.unique(t)
    surv = []
    s = 1.0
    for ut in uniq:
        at_risk = (t >= ut).sum()
        if at_risk > 0:
            s *= 1.0 - float(((t == ut) & (e == 1)).sum()) / float(at_risk)
        surv.append(s)
    return uniq, np.asarray(surv, dtype=np.float64)


def _km_surv_at(uniq_t: np.ndarray, surv: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(uniq_t, query_t, side="right") - 1
    out = np.ones_like(query_t, dtype=np.float64)
    mask = idx >= 0
    out[mask] = surv[idx[mask]]
    return out


def integrated_brier_score_local(
    s_pred: np.ndarray,
    y_time: np.ndarray,
    y_event: np.ndarray,
    eval_times: np.ndarray,
    bin_time_grid: np.ndarray,
) -> float:
    try:
        uniq_c, g_surv = _km_fit(y_time, 1 - y_event)
        bs_list = []
        for t in eval_times:
            idx = max(0, min(int(np.searchsorted(bin_time_grid, t, side="right") - 1), s_pred.shape[1] - 1))
            s_t = s_pred[:, idx]
            y_it = (y_time > t).astype(float)
            g_time = _km_surv_at(uniq_c, g_surv, y_time)
            g_t = _km_surv_at(uniq_c, g_surv, np.array([t], dtype=np.float64))[0]
            weights = np.zeros_like(y_time, dtype=np.float64)
            case = (y_time <= t) & (y_event == 1)
            control = y_time > t
            weights[case] = 1.0 / np.maximum(g_time[case], 1e-8)
            weights[control] = 1.0 / max(float(g_t), 1e-8)
            if weights.sum() > 0:
                bs_list.append(np.average((y_it - s_t) ** 2, weights=weights))
        return float(np.nanmean(bs_list)) if bs_list else 0.0
    except Exception as exc:
        print(f"[Metric] IBS failed: {exc}")
        return 0.0


def time_dependent_auc_local(
    s_pred: np.ndarray,
    y_time: np.ndarray,
    y_event: np.ndarray,
    eval_times: np.ndarray,
    bin_time_grid: np.ndarray,
) -> float:
    try:
        uniq_c, g_surv = _km_fit(y_time, 1 - y_event)
        aucs = []
        for t in eval_times:
            is_case = (y_time <= t) & (y_event == 1)
            is_control = y_time > t
            if is_case.sum() == 0 or is_control.sum() == 0:
                continue
            idx = max(0, min(int(np.searchsorted(bin_time_grid, t, side="right") - 1), s_pred.shape[1] - 1))
            score = 1.0 - s_pred[:, idx]
            g_time = _km_surv_at(uniq_c, g_surv, y_time)
            g_t = _km_surv_at(uniq_c, g_surv, np.array([t], dtype=np.float64))[0]
            weights = np.zeros_like(y_time, dtype=np.float64)
            weights[is_case] = 1.0 / np.maximum(g_time[is_case], 1e-8)
            weights[is_control] = 1.0 / max(float(g_t), 1e-8)
            mask = is_case | is_control
            aucs.append(roc_auc_score(is_case.astype(int)[mask], score[mask], sample_weight=weights[mask]))
        return float(np.nanmean(aucs)) if aucs else 0.5
    except Exception as exc:
        print(f"[Metric] TD-AUC failed: {exc}")
        return 0.5


def survival_to_lifetime_metrics(
    s_pred: np.ndarray,
    data: Dict[str, np.ndarray],
    bin_edges: np.ndarray,
) -> Dict[str, np.ndarray | float]:
    s_pred = np.clip(np.asarray(s_pred, dtype=np.float64), 1e-7, 1.0)
    y_time = data["time"].astype(np.float64)
    y_event = data["event"].astype(np.int64)
    last_ts = data["last_ts"].astype(np.float64)

    bin_grid = bin_edges[1:].astype(np.float64)
    bin_centers = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).astype(np.float64)
    t_max = float(bin_edges[-1])
    eval_times = np.linspace(t_max / 20.0, t_max * 0.9, 20)

    s_prev = np.concatenate([np.ones((s_pred.shape[0], 1), dtype=np.float64), s_pred[:, :-1]], axis=1)
    pmf_raw = np.clip(s_prev - s_pred, 0.0, 1.0)
    pmf_a = pmf_raw / np.maximum(pmf_raw.sum(axis=1, keepdims=True), 1e-8)
    tte_pred_a = (pmf_a * bin_centers.reshape(1, -1)).sum(axis=1)
    tte_pred_b = (pmf_raw * bin_centers.reshape(1, -1)).sum(axis=1) + s_pred[:, -1] * t_max
    risk = -tte_pred_a
    rul_pred_a = np.maximum(tte_pred_a - last_ts, 0.0)
    rul_pred_b = np.maximum(tte_pred_b - last_ts, 0.0)

    mask = y_event == 1
    if int(mask.sum()) > 0:
        rul_true = np.maximum(y_time - last_ts, 0.0)
        tte_rmse_a = float(np.sqrt(mean_squared_error(y_time[mask], tte_pred_a[mask])))
        tte_mae_a = float(mean_absolute_error(y_time[mask], tte_pred_a[mask]))
        rul_rmse_a = float(np.sqrt(mean_squared_error(rul_true[mask], rul_pred_a[mask])))
        rul_mae_a = float(mean_absolute_error(rul_true[mask], rul_pred_a[mask]))
        tte_rmse_b = float(np.sqrt(mean_squared_error(y_time[mask], tte_pred_b[mask])))
        tte_mae_b = float(mean_absolute_error(y_time[mask], tte_pred_b[mask]))
        rul_rmse_b = float(np.sqrt(mean_squared_error(rul_true[mask], rul_pred_b[mask])))
        rul_mae_b = float(mean_absolute_error(rul_true[mask], rul_pred_b[mask]))
    else:
        tte_rmse_a = tte_mae_a = rul_rmse_a = rul_mae_a = 0.0
        tte_rmse_b = tte_mae_b = rul_rmse_b = rul_mae_b = 0.0

    return {
        "c_index": concordance_index_fast(risk, y_time, y_event),
        "ibs": integrated_brier_score_local(s_pred, y_time, y_event, eval_times, bin_grid),
        "td_auc": time_dependent_auc_local(s_pred, y_time, y_event, eval_times, bin_grid),
        "tte_rmse_A": tte_rmse_a,
        "tte_mae_A": tte_mae_a,
        "rul_rmse_A": rul_rmse_a,
        "rul_mae_A": rul_mae_a,
        "tte_rmse_B": tte_rmse_b,
        "tte_mae_B": tte_mae_b,
        "rul_rmse_B": rul_rmse_b,
        "rul_mae_B": rul_mae_b,
        "risk": risk,
        "tte_pred_A": tte_pred_a,
        "tte_pred_B": tte_pred_b,
        "rul_pred_A": rul_pred_a,
        "rul_pred_B": rul_pred_b,
    }


def print_metrics(label: str, metrics: Dict[str, float]) -> None:
    print(f"\n[{label}] Results:")
    print(f"  > C-index:  {metrics['c_index']:.4f}")
    print(f"  > IBS:      {metrics['ibs']:.4f}")
    print(f"  > TD-AUC:   {metrics['td_auc']:.4f}")
    print(
        "  > [Formula A] "
        f"TTE RMSE: {metrics['tte_rmse_A']:.2f}   TTE MAE: {metrics['tte_mae_A']:.2f}   "
        f"RUL RMSE: {metrics['rul_rmse_A']:.2f}   RUL MAE: {metrics['rul_mae_A']:.2f}"
    )
    print(
        "  > [Formula B] "
        f"TTE RMSE: {metrics['tte_rmse_B']:.2f}   TTE MAE: {metrics['tte_mae_B']:.2f}   "
        f"RUL RMSE: {metrics['rul_rmse_B']:.2f}   RUL MAE: {metrics['rul_mae_B']:.2f}"
    )


def train_deephit(args: argparse.Namespace, train: Dict[str, np.ndarray], selection: Dict[str, np.ndarray], bin_edges: np.ndarray):
    try:
        from pycox.models import DeepHitSingle
        from pycox.preprocessing.label_transforms import LabTransDiscreteTime
        import torchtuples as tt
    except ImportError as exc:
        raise RuntimeError("DeepHit baseline requires pycox and torchtuples") from exc

    device = resolve_device(args.device)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train["x"]).astype("float32")
    x_selection = scaler.transform(selection["x"]).astype("float32")

    labtrans = LabTransDiscreteTime(bin_edges[1:].astype(np.float64))
    y_train = labtrans.fit_transform(train["time"].astype("float64"), train["event"].astype("float64"))
    y_selection = labtrans.transform(selection["time"].astype("float64"), selection["event"].astype("float64"))

    hidden = [args.hidden] * args.layers
    net = tt.practical.MLPVanilla(
        x_train.shape[1],
        hidden,
        labtrans.out_features,
        batch_norm=True,
        dropout=args.dropout,
    )
    model = DeepHitSingle(
        net,
        tt.optim.Adam(args.lr),
        alpha=args.alpha,
        sigma=args.sigma,
        duration_index=labtrans.cuts,
    )
    model.net.to(device)
    if hasattr(model, "set_device"):
        model.set_device(device)

    callbacks = [tt.callbacks.EarlyStopping(patience=args.patience)]
    print(
        "[DeepHit] "
        f"features={x_train.shape[1]} bins={labtrans.out_features} "
        f"train={len(x_train)} selection={len(x_selection)} device={device}"
    )
    log = model.fit(
        x_train,
        y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        val_data=(x_selection, y_selection),
        verbose=True,
    )
    return model, scaler, labtrans, log


def predict_survival(model, scaler: StandardScaler, data: Dict[str, np.ndarray]) -> np.ndarray:
    x = scaler.transform(data["x"]).astype("float32")
    surv_df = model.predict_surv_df(x)
    return np.clip(surv_df.values.T.astype(np.float64), 1e-7, 1.0)


def strip_arrays(metrics: Dict[str, np.ndarray | float]) -> Dict[str, float]:
    return {k: float(v) for k, v in metrics.items() if not isinstance(v, np.ndarray)}


def write_outputs(
    args: argparse.Namespace,
    split,
    bin_edges: np.ndarray,
    selection_metrics: Dict[str, np.ndarray | float],
    test_metrics: Dict[str, np.ndarray | float],
    test_data: Dict[str, np.ndarray],
) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    serial = {
        "args": vars(args),
        "split": {
            "train_vehicles": len(split.train),
            "selection_val_vehicles": len(split.selection_val),
            "survival_test_vehicles": len(split.survival_test),
        },
        "bin_edges": bin_edges.tolist(),
        "selection_val": strip_arrays(selection_metrics),
        "survival_test": strip_arrays(test_metrics),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(serial, f, ensure_ascii=False, indent=2)

    rows = []
    for metric in ["c_index", "ibs", "td_auc", "rul_rmse_A", "rul_mae_A", "tte_rmse_A", "tte_mae_A"]:
        rows.append(
            {
                "任务": TASK_NAME,
                "指标类型": METRIC_TYPE,
                "评估口径": EVAL_PROTOCOL,
                "对比模型": "DeepHit",
                "指标": metric,
                "基线结果": strip_arrays(test_metrics)[metric],
                "本方法结果": "",
                "提升比例": "",
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "comparison_results.csv", index=False)

    pred = pd.DataFrame(
        {
            "vehicle_id": test_data["vid"],
            "time": test_data["time"],
            "event": test_data["event"].astype(int),
            "last_ts": test_data["last_ts"],
            "risk": test_metrics["risk"],
            "tte_pred_A": test_metrics["tte_pred_A"],
            "tte_pred_B": test_metrics["tte_pred_B"],
            "rul_pred_A": test_metrics["rul_pred_A"],
            "rul_pred_B": test_metrics["rul_pred_B"],
        }
    )
    pred.to_csv(out_dir / "survival_test_predictions.csv", index=False)
    print(f"[Output] wrote {out_dir / 'metrics.json'}")
    print(f"[Output] wrote {out_dir / 'comparison_results.csv'}")
    print(f"[Output] wrote {out_dir / 'survival_test_predictions.csv'}")


def save_model_bundle(args, model, scaler: StandardScaler, labtrans) -> None:
    if not args.save_path:
        return
    path = Path(args.save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.net.state_dict(),
            "scaler": scaler,
            "duration_index": np.asarray(labtrans.cuts, dtype=np.float64),
            "args": vars(args),
        },
        path,
    )
    print(f"[Output] saved DeepHit bundle to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair DeepHit baseline for Scania survival-test evaluation")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out_dir", default="result/deephit_scania_survival_fair")
    parser.add_argument("--save_path", default="checkpoints/deephit_scania_survival_fair.pt")
    parser.add_argument("--preproc_state", default="")
    parser.add_argument("--preproc_state_out", default="checkpoints/deephit_scania_survival_fair_preproc.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--selection_val_ratio", type=float, default=0.15)
    parser.add_argument("--survival_test_ratio", type=float, default=0.15)
    parser.add_argument("--num_surv_bins", type=int, default=50)
    parser.add_argument("--rformer_win_len", type=int, default=8)
    parser.add_argument("--train_max_windows", type=int, default=32)
    parser.add_argument("--feature_mode", choices=["window_flat", "last_tab"], default="window_flat")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--sigma", type=float, default=0.1)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(args.seed)

    v_train, v_selection, v_test, preprocessor, bin_edges, split = load_vehicle_splits(args)
    train = vehicle_features(v_train, preprocessor, bin_edges, args.feature_mode)
    selection = vehicle_features(v_selection, preprocessor, bin_edges, args.feature_mode)
    test = vehicle_features(v_test, preprocessor, bin_edges, args.feature_mode)
    print(
        "[Data] vehicle samples: "
        f"train={len(train['time'])} events={int(train['event'].sum())}, "
        f"selection={len(selection['time'])} events={int(selection['event'].sum())}, "
        f"survival-test={len(test['time'])} events={int(test['event'].sum())}"
    )

    model, scaler, labtrans, _ = train_deephit(args, train, selection, bin_edges)
    save_model_bundle(args, model, scaler, labtrans)

    selection_surv = predict_survival(model, scaler, selection)
    test_surv = predict_survival(model, scaler, test)
    selection_metrics = survival_to_lifetime_metrics(selection_surv, selection, bin_edges)
    test_metrics = survival_to_lifetime_metrics(test_surv, test, bin_edges)
    print_metrics("Selection-Val", selection_metrics)
    print_metrics("Survival-Test", test_metrics)
    write_outputs(args, split, bin_edges, selection_metrics, test_metrics, test)


if __name__ == "__main__":
    main()
