from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data_provider.preprocess_scania4class import ScaniaTransformerPreprocessor
from exp.run_scania_update import (
    PAD_VALUE,
    ScaniaSurvivalDataset,
    Tee,
    discrete_survival_nll,
    integrated_brier_score,
    time_dependent_auc,
    transformer_collate_fn_surv,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RNNSurvivalModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_bins: int,
        cell: str,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.cell = cell
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, num_bins)
        self.bidirectional = bidirectional

    def forward(self, X: torch.Tensor, padding_mask: torch.Tensor | None = None):
        # 不用 pack_padded_sequence: clamp(min=1) 会让 mask 全 0 样本只见首帧而退化.
        # 直接对完整序列前向, 然后取最后一个 valid 位的 hidden state (RNN 序列分类标准做法).
        if padding_mask is not None:
            X = X * padding_mask.unsqueeze(-1).to(dtype=X.dtype)
        out, _ = self.rnn(X)   # (B, T, H*dirs)

        B = X.size(0)
        if padding_mask is None:
            last_idx = torch.full((B,), X.size(1) - 1, dtype=torch.long, device=X.device)
        else:
            lengths = padding_mask.sum(dim=1).long()
            # mask 全 0 时, 退回看完整序列的最后一帧 (避免 last_idx=0 退化)
            lengths = torch.where(lengths > 0, lengths, torch.full_like(lengths, X.size(1)))
            last_idx = (lengths - 1).clamp(min=0)
        feat = out[torch.arange(B, device=X.device), last_idx]   # gather last valid hidden
        return {"hazard_logits": self.head(self.dropout(feat))}


def sequence_stat_features(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    feats = []
    for x, m in zip(X, M):
        valid = m.astype(bool)
        xv = x[valid]
        if xv.size == 0:
            xv = np.zeros((1, x.shape[1]), dtype=np.float32)
        mean = xv.mean(axis=0)
        std = xv.std(axis=0)
        xmin = xv.min(axis=0)
        xmax = xv.max(axis=0)
        first = xv[0]
        last = xv[-1]
        trend = last - first
        frac = np.asarray([float(valid.mean())], dtype=np.float32)
        feats.append(np.concatenate([mean, std, xmin, xmax, first, last, trend, frac], axis=0))
    return np.asarray(feats, dtype=np.float32)


class DiscreteSVMHazardAdapter(nn.Module):
    def __init__(self, clf, num_bins: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.clf = clf
        self.num_bins = int(num_bins)
        self.temperature = float(max(temperature, 1e-6))

    def forward(self, X: torch.Tensor, padding_mask: torch.Tensor | None = None):
        device = X.device
        if padding_mask is None:
            padding_mask = torch.ones(X.size(0), X.size(1), device=X.device, dtype=torch.long)

        feats = sequence_stat_features(
            X.detach().cpu().numpy(),
            padding_mask.detach().cpu().numpy(),
        )
        scores = self.clf.decision_function(feats)
        classes = np.asarray(self.clf.classes_, dtype=np.int64)

        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)

        full_scores = np.full((feats.shape[0], self.num_bins), -30.0, dtype=np.float64)
        valid_classes = (classes >= 0) & (classes < self.num_bins)
        full_scores[:, classes[valid_classes]] = scores[:, valid_classes]
        full_scores = full_scores / self.temperature
        full_scores -= full_scores.max(axis=1, keepdims=True)
        pmf = np.exp(full_scores)
        pmf = pmf / np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)

        surv_before = np.concatenate(
            [np.ones((pmf.shape[0], 1)), 1.0 - np.cumsum(pmf[:, :-1], axis=1)],
            axis=1,
        )
        hazard = pmf / np.maximum(surv_before, 1e-8)
        hazard = np.clip(hazard, 1e-6, 1.0 - 1e-6)
        logits = np.log(hazard / (1.0 - hazard)).astype(np.float32)
        return {"hazard_logits": torch.from_numpy(logits).to(device)}


def train_one_epoch(model, loader, optimizer, device, epoch: int, reg_weight: float, cens_weight: float = 0.15):
    model.train()
    losses = []
    reg_losses = []
    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()
    T_max = float(loader.dataset.T_max)

    pbar = tqdm(loader, desc=f"Train Ep {epoch}")
    for xb, maskb, time_idx, delta, _, Y, _lts in pbar:
        xb = xb.to(device)
        maskb = maskb.to(device)
        time_idx = time_idx.to(device)
        delta = delta.to(device)
        Y = Y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb, padding_mask=maskb)["hazard_logits"]
        loss_nll = discrete_survival_nll(logits, time_idx, delta)

        log_h = -F.softplus(-logits)
        log_1mh = -F.softplus(logits)
        log_S_all = torch.cumsum(log_1mh, dim=1)
        log_S_prev = torch.cat([torch.zeros(logits.size(0), 1, device=device), log_S_all[:, :-1]], dim=1)
        f_prob = torch.exp(log_S_prev + log_h)
        f_prob = f_prob / (f_prob.sum(dim=1, keepdim=True) + 1e-8)
        pred_time = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1) + torch.exp(log_S_all[:, -1]) * T_max

        # 已发生故障 (delta=1) 的 RMSE
        fail_mask = (delta == 1).float()
        if fail_mask.sum() > 0:
            loss_reg = torch.sqrt((fail_mask * (pred_time - Y) ** 2).sum() / fail_mask.sum() + 1e-6)
        else:
            loss_reg = torch.tensor(0.0, device=device)

        # Censored (delta=0) 单边惩罚: 若预测寿命 < 已观察到的 Y, 才惩罚
        cens_mask = (delta == 0).float()
        if cens_mask.sum() > 0:
            cens_excess = F.relu(Y - pred_time)
            loss_cens = torch.sqrt((cens_mask * cens_excess ** 2).sum() / cens_mask.sum() + 1e-6)
        else:
            loss_cens = torch.tensor(0.0, device=device)

        loss = loss_nll + reg_weight * loss_reg + cens_weight * loss_cens
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().cpu()))
        reg_losses.append(float(loss_reg.detach().cpu()))
        pbar.set_postfix({"Loss": f"{losses[-1]:.3f}", "RMSE": f"{reg_losses[-1]:.1f}"})

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate_metrics_dict(model, loader, device, mode: str):
    model.eval()
    all_time, all_event, all_risk, all_S, all_T_pred, all_lts = [], [], [], [], [], []

    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()
    T_max = float(loader.dataset.T_max)

    for xb, maskb, _, delta, _, Y_target, lts in tqdm(loader, desc=f"Eval {mode}"):
        xb, maskb = xb.to(device), maskb.to(device)
        logits = model(xb, padding_mask=maskb)["hazard_logits"]

        log_h = -F.softplus(-logits)
        log_1mh = -F.softplus(logits)
        log_S_all = torch.cumsum(log_1mh, dim=1)
        S = torch.exp(log_S_all)

        log_S_prev = torch.cat([torch.zeros(logits.size(0), 1, device=device), log_S_all[:, :-1]], dim=1)
        f_prob = torch.exp(log_S_prev + log_h)
        f_prob = f_prob / (f_prob.sum(dim=1, keepdim=True) + 1e-8)
        E_T = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1)
        risk = -E_T

        all_time.append(Y_target.cpu())
        all_event.append(delta.cpu())
        all_risk.append(risk.detach().cpu())
        all_S.append(S.detach().cpu())
        all_T_pred.append(E_T.detach().cpu())
        all_lts.append(lts.cpu())

    times = torch.cat(all_time).numpy()
    events = torch.cat(all_event).numpy().astype(int)
    risks = torch.cat(all_risk).numpy()
    S_preds = torch.cat(all_S).numpy()
    T_preds = torch.cat(all_T_pred).numpy()
    lts_arr = torch.cat(all_lts).numpy()

    # ---- 诊断: 为什么 C-index 卡 0.5 ----
    print(f"[Debug] E_T  mean/std/min/max: {T_preds.mean():.2f} / {T_preds.std():.4f} / {T_preds.min():.2f} / {T_preds.max():.2f}")
    print(f"[Debug] risk mean/std/min/max: {risks.mean():.4f} / {risks.std():.6f} / {risks.min():.4f} / {risks.max():.4f}")
    print(f"[Debug] times mean/std: {times.mean():.2f} / {times.std():.2f}    events sum: {events.sum()}/{len(events)}")
    print(f"[Debug] unique risk count: {len(np.unique(np.round(risks, 4)))}/{len(risks)}")

    # 向量化 C-index (lifelines 在大量 ties 下卡 0.5, 此版用 numpy 广播比 Python loop 快 100x+)
    def _manual_c(r, t, e, max_n=5000):
        r = np.asarray(r); t = np.asarray(t); e = np.asarray(e)
        n = len(t)
        if n > max_n:
            rng = np.random.RandomState(0)
            idx = rng.choice(n, max_n, replace=False)
            r, t, e = r[idx], t[idx], e[idx]
        is_event = (e == 1)
        if not is_event.any(): return 0.5
        t_i = t[is_event][:, None]; r_i = r[is_event][:, None]
        t_j = t[None, :];           r_j = r[None, :]
        valid = t_j > t_i
        den = valid.sum()
        if den == 0: return 0.5
        concord = ((r_i > r_j) & valid).sum()
        ties    = ((r_i == r_j) & valid).sum()
        return (concord + 0.5 * ties) / den
    cidx = _manual_c(risks, times, events)   # risk=-E_T, 高 risk → 短寿命

    eval_times = np.linspace(times.min(), np.percentile(times, 95), 20)
    ibs = integrated_brier_score(S_preds, times, events, eval_times, bin_edges[1:])
    td_auc = time_dependent_auc(S_preds, times, events, eval_times, bin_edges[1:])

    fail_mask = events == 1
    if fail_mask.sum() > 0:
        rmse = np.sqrt(mean_squared_error(times[fail_mask], T_preds[fail_mask]))
        mae = mean_absolute_error(times[fail_mask], T_preds[fail_mask])
    else:
        rmse = mae = 0.0

    metrics = {
        "c_index": float(cidx), "ibs": float(ibs), "td_auc": float(td_auc),
        "rmse": float(rmse), "mae": float(mae),
    }
    print(
        f"[{mode}] C-index: {metrics['c_index']:.4f} | IBS: {metrics['ibs']:.4f} | "
        f"TD-AUC: {metrics['td_auc']:.4f}"
    )
    print(f"  > RMSE: {rmse:.2f}")
    print(f"  > MAE:  {mae:.2f}")
    return metrics


def build_data(args):
    print("[Data] Loading CSVs...")
    df_tr_oper = pd.read_csv(args.train_oper)
    df_tr_tte = pd.read_csv(args.train_tte)
    df_tr_spec = pd.read_csv(args.train_spec)
    df_va_oper = pd.read_csv(args.val_oper)
    df_va_spec = pd.read_csv(args.val_spec)
    df_va_labels = pd.read_csv(args.val_labels)
    df_te_oper = pd.read_csv(args.test_oper)
    df_te_spec = pd.read_csv(args.test_spec)
    df_te_labels = pd.read_csv(args.test_labels)

    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len,
        stride=args.rformer_win_len,
        max_patches=32,
    )
    preprocessor.fit(df_tr_oper, df_tr_spec)

    print("[Data] Building sequences...")
    v_train_full = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")
    v_val = preprocessor.build_vehicle_sequences(df_va_oper, df_va_spec, df_va_labels, mode="val")
    v_test = preprocessor.build_vehicle_sequences(df_te_oper, df_te_spec, df_te_labels, mode="test")

    print("[Data] Splitting by vehicle id...")
    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)
    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val_int = [v for v in v_train_full if v["vid"] in val_vids]

    print("[Preproc] Calculating quantile bin edges from train failures only...")
    T_list = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in v_tr]
    global_T_max = float(max(T_list)) if T_list else 100.0
    failure_times = [float(v["tte"]) for v in v_tr if int(v.get("repair_flag", 0)) == 1]
    if len(failure_times) < args.num_surv_bins * 2:
        global_bin_edges = np.linspace(0, global_T_max, args.num_surv_bins + 1)
    else:
        global_bin_edges = np.percentile(failure_times, np.linspace(0, 100, args.num_surv_bins + 1))
    global_bin_edges[0] = 0.0
    global_bin_edges[-1] = max(global_bin_edges[-1], global_T_max) + 1e-3
    global_bin_edges = np.unique(global_bin_edges)
    global_bin_edges.sort()
    real_num_bins = len(global_bin_edges) - 1
    print(f"  > Generated {real_num_bins} bins.")

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(
        {
            "bin_edges": global_bin_edges,
            "num_surv_bins": real_num_bins,
            "T_max": float(global_T_max),
            "diff_scaler": preprocessor.diff_scaler,
            "spec_vocab": preprocessor.spec_vocab,
        },
        os.path.join(args.output_dir, f"scania_preproc_quant_{args.num_surv_bins}_svm_rnn.pt"),
    )

    def create_loader(v_list, mode):
        ds = ScaniaSurvivalDataset(
            v_list,
            bin_edges=global_bin_edges,
            preprocessor=preprocessor,
            mode=mode,
            T_max=global_T_max,
        )
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(mode == "train"),
            collate_fn=transformer_collate_fn_surv,
            num_workers=args.num_workers,
            drop_last=False,
        )

    X0_np, _ = preprocessor.build_patches(v_train_full[0]["seq"])
    input_dim = int(X0_np.shape[1] * X0_np.shape[2])
    return SimpleNamespace(
        train_loader=create_loader(v_tr, "train"),
        val_loader=create_loader(v_val_int, "val"),
        input_dim=input_dim,
        num_bins=real_num_bins,
        T_max=global_T_max,
        bin_edges=global_bin_edges,
    )


def collect_svm_training_data(loader):
    xs, ys = [], []
    for xb, maskb, time_idx, _, _, _, _ in tqdm(loader, desc="SVM feature extraction"):
        xs.append(sequence_stat_features(xb.numpy(), maskb.numpy()))
        ys.append(time_idx.numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def run_svm(args, data):
    X_train, y_train = collect_svm_training_data(data.train_loader)
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=args.svm_c, class_weight="balanced", max_iter=args.svm_max_iter, random_state=args.seed),
    )
    print("[Train] Start training discretized survival SVM...")
    clf.fit(X_train, y_train)
    model = DiscreteSVMHazardAdapter(clf, data.num_bins, temperature=args.svm_temperature).to(args.device)
    metrics = evaluate_metrics_dict(model, data.val_loader, torch.device(args.device), mode="Val-Int/SVM")
    joblib.dump(clf, os.path.join(args.output_dir, "scania_svm_discrete_survival_baseline.joblib"))
    return {"model": "SVM", **metrics}


def run_rnn(args, data, model_name: str):
    device = torch.device(args.device)
    model = RNNSurvivalModel(
        input_dim=data.input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.rnn_layers,
        dropout=args.dropout,
        num_bins=data.num_bins,
        cell=model_name,
        bidirectional=args.bidirectional,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best = None
    best_c = -1.0
    best_path = os.path.join(args.output_dir, f"scania_{model_name}_survival_baseline_update.pt")
    patience_left = args.patience

    print(f"[Train] Start training {model_name.upper()} survival baseline...")
    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(model, data.train_loader, optimizer, device, epoch,
                                   args.reg_weight, getattr(args, "cens_weight", 0.15))
        print(f"  >> [Train] Epoch {epoch} Average Loss: {avg_loss:.4f}")
        scheduler.step()
        metrics = evaluate_metrics_dict(model, data.val_loader, device, mode=f"Val-Int/{model_name.upper()}")
        if metrics["c_index"] > best_c:
            best_c = metrics["c_index"]
            best = metrics
            patience_left = args.patience
            torch.save(model.state_dict(), best_path)
            print(f"--> [Save] Best {model_name.upper()} model saved: C-index={best_c:.4f}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("[Early Stop]")
                break

    return {"model": model_name.upper(), **(best or metrics)}


def main(args):
    set_seed(args.seed)
    if args.log_path:
        os.makedirs(os.path.dirname(args.log_path) or ".", exist_ok=True)
        log_fh = open(args.log_path, "w", encoding="utf-8")
        sys.stdout = Tee(sys.__stdout__, log_fh)
        sys.stderr = Tee(sys.__stderr__, log_fh)

    os.makedirs(args.output_dir, exist_ok=True)
    data = build_data(args)
    selected = ["svm", "gru", "lstm"] if args.models == "all" else [m.strip().lower() for m in args.models.split(",")]

    rows = []
    for model_name in selected:
        if model_name == "svm":
            rows.append(run_svm(args, data))
        elif model_name in {"gru", "lstm"}:
            rows.append(run_rnn(args, data, model_name))
        else:
            raise ValueError(f"Unknown model: {model_name}")

    result_path = os.path.join(args.output_dir, "scania_svm_gru_lstm_survival_results.csv")
    pd.DataFrame(rows).to_csv(result_path, index=False)
    print("\n[Summary]")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"[Save] Results written to {result_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_oper", type=str, default="./data/scania/train_operational_readouts.csv")
    p.add_argument("--train_tte", type=str, default="./data/scania/train_tte.csv")
    p.add_argument("--train_spec", type=str, default="./data/scania/train_specifications.csv")
    p.add_argument("--val_oper", type=str, default="./data/scania/validation_operational_readouts.csv")
    p.add_argument("--val_spec", type=str, default="./data/scania/validation_specifications.csv")
    p.add_argument("--val_labels", type=str, default="./data/scania/validation_labels.csv")
    p.add_argument("--test_oper", type=str, default="./data/scania/test_operational_readouts.csv")
    p.add_argument("--test_spec", type=str, default="./data/scania/test_specifications.csv")
    p.add_argument("--test_labels", type=str, default="./data/scania/test_labels.csv")
    p.add_argument("--models", type=str, default="all", help="all or comma-separated list: svm,gru,lstm")
    p.add_argument("--output_dir", type=str, default="checkpoints/scania_svm_rnn_baselines_update")
    p.add_argument("--log_path", type=str, default="")

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--rnn_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--reg_weight", type=float, default=0.8, help="RMSE 辅助损失权重 (与主模型对等: 0.8)")
    p.add_argument("--cens_weight", type=float, default=0.15, help="Censored 单边惩罚权重 (与主模型对等: 0.15)")

    p.add_argument("--svm_c", type=float, default=1.0)
    p.add_argument("--svm_max_iter", type=int, default=10000)
    p.add_argument("--svm_temperature", type=float, default=1.0)

    p.add_argument("--num_surv_bins", type=int, default=30)
    p.add_argument("--rformer_win_len", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=24)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)

    parsed = p.parse_args()
    if not parsed.log_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        parsed.log_path = os.path.join(parsed.output_dir, f"scania_svm_rnn_baselines_{ts}.log")
    main(parsed)
