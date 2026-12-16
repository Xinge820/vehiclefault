# run_scania4ml.py
# 修复版：已修正分位数分箱的数据泄露问题 + 新增 RMSE 辅助损失
# 逻辑顺序：构建序列 -> 划分训练/验证集 -> 仅基于训练集计算分箱 -> 训练

from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error
import joblib

# 导入你的预处理器
from data_provider.preprocess_scania4class import ScaniaTransformerPreprocessor


# ==========================================================
# 1. Metric Helpers (IBS, TD-AUC, RUL)
# ==========================================================
def _km_fit(times, events):
    """Kaplan-Meier fitter for censoring distribution (G)."""
    order = np.argsort(times)
    t, e = times[order], events[order]
    uniq = np.unique(t)
    surv = []
    s = 1.0
    for ut in uniq:
        at_risk = (t >= ut).sum()
        if at_risk > 0:
            s *= (1.0 - ((t == ut) & (e == 1)).sum() / at_risk)
        surv.append(s)
    return uniq, np.asarray(surv, dtype=np.float64)


def _km_surv_at(uniq_t, surv, query_t):
    """Get survival probability at query_t from KM curve."""
    idx = np.searchsorted(uniq_t, query_t, side="right") - 1
    out = np.ones_like(query_t, dtype=np.float64)
    mask = idx >= 0
    out[mask] = surv[idx[mask]]
    return out


def integrated_brier_score(S_pred, y_time, y_event, eval_times, bin_time_grid):
    """Compute IBS using IPCW."""
    try:
        # Fit KM on censoring (swap event 0/1)
        uniq_c, G = _km_fit(y_time, 1 - y_event)
        bs_list = []
        for t in eval_times:
            idx = np.searchsorted(bin_time_grid, t, side="right")
            idx = int(np.clip(idx, 0, S_pred.shape[1] - 1))
            S_t = S_pred[:, idx]

            y_it = (y_time > t).astype(float)

            G_T = _km_surv_at(uniq_c, G, y_time)
            G_t = _km_surv_at(uniq_c, G, np.array([t]))[0]
            w = np.zeros_like(y_time)

            mask_case = (y_time <= t) & (y_event == 1)
            mask_control = (y_time > t)

            w[mask_case] = 1.0 / np.maximum(G_T[mask_case], 1e-8)
            w[mask_control] = 1.0 / np.maximum(G_t, 1e-8)

            if w.sum() > 0:
                bs = np.average((y_it - S_t) ** 2, weights=w)
                bs_list.append(bs)
        return float(np.nanmean(bs_list)) if bs_list else 0.0
    except:
        return 0.0


def time_dependent_auc(S_pred, y_time, y_event, eval_times, bin_time_grid):
    """Compute Time-Dependent AUC."""
    try:
        uniq_c, G = _km_fit(y_time, 1 - y_event)
        aucs = []
        for t in eval_times:
            is_case = (y_time <= t) & (y_event == 1)
            is_control = (y_time > t)
            if is_case.sum() == 0 or is_control.sum() == 0: continue

            idx = np.searchsorted(bin_time_grid, t, side="right")
            idx = int(np.clip(idx, 0, S_pred.shape[1] - 1))
            risk_score = 1.0 - S_pred[:, idx]

            G_T = _km_surv_at(uniq_c, G, y_time)
            G_t = _km_surv_at(uniq_c, G, np.array([t]))[0]
            w = np.zeros_like(y_time)
            w[is_case] = 1 / np.maximum(G_T[is_case], 1e-8)
            w[is_control] = 1 / np.maximum(G_t, 1e-8)

            try:
                sub_w = w[is_case | is_control]
                sub_y = is_case.astype(int)[is_case | is_control]
                sub_s = risk_score[is_case | is_control]
                aucs.append(roc_auc_score(sub_y, sub_s, sample_weight=sub_w))
            except:
                pass
        return np.nanmean(aucs) if aucs else 0.5
    except:
        return 0.5


# ==========================================================
# 2. Loss Function & Models
# ==========================================================
def discrete_survival_nll(logits: torch.Tensor, time_idx: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Discrete-time hazard NLL."""
    if logits.dim() != 2:
        raise RuntimeError(f"Expected logits as (B,K), got {tuple(logits.shape)}")

    B, K = logits.shape
    idx = time_idx.long().clamp(min=0, max=K - 1)
    delta = delta.to(dtype=logits.dtype).view(-1)

    log_h = -F.softplus(-logits)
    log_1mh = -F.softplus(logits)
    cumsum_log_1mh = torch.cumsum(log_1mh, dim=1)

    idxm1 = (idx - 1).clamp(min=0)
    s_before = cumsum_log_1mh.gather(1, idxm1.view(B, 1)).view(-1)
    s_before = torch.where(idx > 0, s_before, torch.zeros_like(s_before))

    log_h_t = log_h.gather(1, idx.view(B, 1)).view(-1)
    log_1mh_t = log_1mh.gather(1, idx.view(B, 1)).view(-1)

    loglik = s_before + delta * log_h_t + (1.0 - delta) * log_1mh_t
    return (-loglik).mean()


from models import PatchTST, TimesNet, iTransformer, ddh

# Padding value alignment
PAD_VALUE = -99.0


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams: s.write(data); s.flush()

    def flush(self):
        for s in self.streams: s.flush()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_finite(name: str, x: torch.Tensor):
    if not torch.isfinite(x).all():
        raise RuntimeError(f"[NaN/Inf Detected] {name} has non-finite values.")


# ==========================================================
# 3. Dataset Class
# ==========================================================
class ScaniaSurvivalDataset(Dataset):
    def __init__(self, vehicles_list, bin_edges: np.ndarray, preprocessor: ScaniaTransformerPreprocessor,
                 mode: str = "train", T_max: float | None = None):
        self.items = []
        self.bin_edges = bin_edges
        self.num_bins = len(bin_edges) - 1
        self.mode = str(mode)
        if T_max is None: raise ValueError("T_max must be provided.")
        self.T_max = float(T_max)

        for v in vehicles_list:
            seq = v["seq"]
            T_obs = int(v.get("T_observed", len(seq)))
            repair_flag = int(v.get("repair_flag", 0))
            tte = v.get("tte", None)
            time_raw = v.get("time_raw", [])

            Y = float(tte) if tte is not None else float(T_obs)
            delta = 1.0 if repair_flag == 1 else 0.0
            Y_clip = max(1e-5, min(Y, self.T_max))
            last_ts = float(time_raw[-1]) if len(time_raw) > 0 else float(T_obs)

            time_idx = np.searchsorted(self.bin_edges, Y_clip, side='right') - 1
            time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

            X_np, M_v = preprocessor.build_patches(seq)
            if X_np.ndim != 3: raise RuntimeError(f"Expected [N,C,P], got {X_np.shape}")

            Np, Cn, Pn = X_np.shape
            inner_pad = (X_np == PAD_VALUE)
            if inner_pad.any():
                X_np = X_np.copy()
                X_np[inner_pad] = 0.0

            pad_patch = np.all(X_np == 0.0, axis=(1, 2))
            if M_v is None:
                M_v = (~pad_patch).astype(np.int64)
            else:
                M_v = np.asarray(M_v).astype(np.int64).reshape(-1)
                M_v = (~pad_patch).astype(np.int64)

            X_np = X_np.reshape(Np, Cn * Pn)
            if (M_v == 0).any(): X_np[M_v == 0, :] = 0.0

            self.items.append((
                torch.from_numpy(X_np.astype(np.float32)),
                torch.from_numpy(M_v.astype(np.int64)),
                torch.tensor(time_idx, dtype=torch.long),
                torch.tensor(delta, dtype=torch.float32),
                torch.tensor(int(v.get("vid", 0)), dtype=torch.long),
                torch.tensor(Y, dtype=torch.float32),
                torch.tensor(last_ts, dtype=torch.float32),
            ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def transformer_collate_fn_surv(batch):
    X, M, T, D, V, Y, L = zip(*batch)
    return (
        torch.stack(X).float(), torch.stack(M).long(), torch.stack(T).long(),
        torch.stack(D).float(), torch.stack(V).long(), torch.stack(Y).float(),
        torch.stack(L).float(),
    )


# ==========================================================
# 4. Model Wrappers
# ==========================================================
class PatchTSTSurvModel(nn.Module):
    def __init__(self, args, input_dim, seq_len, num_bins):
        super().__init__()
        ts_args = SimpleNamespace(
            task_name="classification", seq_len=seq_len, pred_len=1,
            enc_in=input_dim, num_class=num_bins,
            d_model=args.d_model, n_heads=args.n_heads, e_layers=args.e_layers,
            d_ff=args.d_ff, dropout=args.dropout, factor=3, activation="gelu",
            patch_len=1, stride=1, padding_patch="end",
        )
        self.backbone = PatchTST.Model(ts_args).float()

    def forward(self, X, padding_mask=None):
        if padding_mask is not None:
            X = X * padding_mask.unsqueeze(-1).to(dtype=X.dtype)
        logits = self.backbone(X, None, None, None)
        if logits.dim() == 3: logits = logits.squeeze(1)
        return {"hazard_logits": logits}


class TimesNetSurvModel(nn.Module):
    def __init__(self, args, input_dim, seq_len, num_bins):
        super().__init__()
        ts_args = SimpleNamespace(
            task_name="classification", seq_len=seq_len, label_len=0, pred_len=0,
            enc_in=input_dim, c_out=input_dim, num_class=num_bins,
            d_model=args.d_model, d_ff=args.d_ff, e_layers=args.e_layers,
            top_k=args.top_k, num_kernels=args.num_kernels, dropout=args.dropout,
            embed=args.embed, freq=args.freq,
        )
        self.backbone = TimesNet.Model(ts_args).float()

    def forward(self, X, padding_mask=None):
        x_mark_enc = None
        if padding_mask is not None:
            pm = padding_mask.to(dtype=X.dtype)
            X = X * pm.unsqueeze(-1)
            x_mark_enc = torch.ones_like(padding_mask, dtype=X.dtype, device=X.device)
        logits = self.backbone(X, x_mark_enc, None, None)
        return {"hazard_logits": logits}


class iTransformerSurvModel(nn.Module):
    def __init__(self, args, input_dim, seq_len, num_bins):
        super().__init__()
        configs = SimpleNamespace(
            task_name="classification", seq_len=seq_len, pred_len=0,
            enc_in=input_dim, num_class=num_bins,
            d_model=args.d_model, n_heads=args.n_heads, e_layers=args.e_layers,
            d_ff=args.d_ff, dropout=args.dropout,
            embed=args.embed, freq=args.freq, factor=3, activation="gelu",
        )
        self.backbone = iTransformer.Model(configs).float()

    def forward(self, X, padding_mask=None):
        if padding_mask is not None:
            X = X * padding_mask.unsqueeze(-1).to(dtype=X.dtype)
        logits = self.backbone(X, None, None, None)
        return {"hazard_logits": logits}


# ==========================================================
# 5. Training & Evaluation Loops
# ==========================================================
def train_one_epoch(model, loader, optimizer, criterion, device, epoch: int):
    model.train()
    losses = []
    pbar = tqdm(loader, desc=f"Train Ep {epoch}")

    # 获取分箱中心点，用于计算期望时间
    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()
    T_max = float(loader.dataset.T_max)

    for xb, maskb, time_idx, delta, _, Y, _lts in pbar:
        xb = xb.to(device)
        maskb = maskb.to(device)
        time_idx = time_idx.to(device)
        delta = delta.to(device)
        Y = Y.to(device)

        optimizer.zero_grad(set_to_none=True)

        out = model(xb, padding_mask=maskb)
        logits = out["hazard_logits"]

        # -----------------------------------------------
        # 1. NLL Loss (基础生存损失)
        # -----------------------------------------------
        loss_nll = criterion(logits, time_idx, delta)

        # -----------------------------------------------
        # 2. RMSE Regression Loss (新增：预测时间与真实时间的误差)
        # -----------------------------------------------
        # 计算期望时间 (E[T])，逻辑同 evaluate_metrics
        log_h = -F.softplus(-logits)
        log_1mh = -F.softplus(logits)
        log_S_all = torch.cumsum(log_1mh, dim=1)

        pad0 = torch.zeros(logits.size(0), 1, device=device, dtype=logits.dtype)
        log_S_prev = torch.cat([pad0, log_S_all[:, :-1]], dim=1)
        log_f = log_S_prev + log_h
        f_prob = torch.exp(log_f)
        S_last = torch.exp(log_S_all[:, -1])
        # Formula B: retain the right-tail survival mass at T_max.
        pred_time = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1) + S_last * T_max

        # 已发生故障 (delta=1) 的 RMSE
        mask_uncensored = (delta == 1).float()
        num_uncensored = mask_uncensored.sum()
        if num_uncensored > 0:
            mse = (mask_uncensored * (pred_time - Y) ** 2).sum() / num_uncensored
            loss_reg = torch.sqrt(mse + 1e-6)
        else:
            loss_reg = torch.tensor(0.0, device=device)

        # Censored 样本 (delta=0) 的单边惩罚: 若预测寿命 < 已观察到的 Y, 才惩罚
        mask_censored = (delta == 0).float()
        num_censored = mask_censored.sum()
        if num_censored > 0:
            cens_excess = F.relu(Y - pred_time)
            mse_cens = (mask_censored * cens_excess ** 2).sum() / num_censored
            loss_cens = torch.sqrt(mse_cens + 1e-6)
        else:
            loss_cens = torch.tensor(0.0, device=device)

        # -----------------------------------------------
        # 3. Combine Loss — 与主模型完全对等的多任务权重
        # -----------------------------------------------
        reg_weight = 0.3
        cens_weight = 0.15
        loss = loss_nll + reg_weight * loss_reg + cens_weight * loss_cens

        if not torch.isfinite(loss).all():
            raise RuntimeError("[NaN/Inf Detected] loss has non-finite values.")

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate_metrics(model, loader, device, mode="val"):
    model.eval()
    all_time, all_event, all_risk, all_S, all_T_pred = [], [], [], [], []

    # Get bin info from dataset
    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()
    T_max = float(loader.dataset.T_max)

    for xb, maskb, _, delta, _, Y_target, _ in tqdm(loader, desc=f"Eval {mode}"):
        xb, maskb = xb.to(device), maskb.to(device)
        out = model(xb, padding_mask=maskb)
        logits = out["hazard_logits"]

        # Survival Func
        log_h = -F.softplus(-logits)
        log_1mh = -F.softplus(logits)
        log_S_all = torch.cumsum(log_1mh, dim=1)
        S = torch.exp(log_S_all)

        # PMF & Expectation (Formula B: keep survival tail mass at T_max)
        pad0 = torch.zeros(logits.size(0), 1, device=device, dtype=logits.dtype)
        log_S_prev = torch.cat([pad0, log_S_all[:, :-1]], dim=1)
        log_f = log_S_prev + log_h
        f_prob = torch.exp(log_f)

        S_last = S[:, -1]
        E_T = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1) + S_last * T_max
        risk = -E_T

        all_time.append(Y_target.cpu())
        all_event.append(delta.cpu())
        all_risk.append(risk.detach().cpu())
        all_S.append(S.detach().cpu())
        all_T_pred.append(E_T.detach().cpu())

    times = torch.cat(all_time).numpy()
    events = torch.cat(all_event).numpy().astype(int)
    risks = torch.cat(all_risk).numpy()
    S_preds = torch.cat(all_S).numpy()
    T_preds = torch.cat(all_T_pred).numpy()

    # 1. C-index (向量化 numpy 实现, 比 Python 双 loop 快 100x+)
    def fast_c_index(r, t, e, max_n=5000):
        r = np.asarray(r); t = np.asarray(t); e = np.asarray(e)
        n = len(t)
        if n > max_n:
            idx = np.random.choice(n, max_n, replace=False)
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

    cidx = fast_c_index(risks, times, events)

    # 2. IBS & TD-AUC
    eval_times = np.linspace(times.min(), np.percentile(times, 95), 20)
    ibs = integrated_brier_score(S_preds, times, events, eval_times, bin_edges[1:])
    td_auc = time_dependent_auc(S_preds, times, events, eval_times, bin_edges[1:])

    mask_fail = (events == 1)
    if mask_fail.sum() > 0:
        # TTE 口径 (绝对寿命): pred = E[T], true = tte
        tte_rmse = np.sqrt(mean_squared_error(times[mask_fail], T_preds[mask_fail]))
        tte_mae = mean_absolute_error(times[mask_fail], T_preds[mask_fail])
    else:
        tte_rmse = tte_mae = 0.0

    print(f"[{mode}] C-index: {cidx:.4f} | IBS: {ibs:.4f} | TD-AUC: {td_auc:.4f} | "
          f"RMSE: {tte_rmse:.2f} | MAE: {tte_mae:.2f}")
    return cidx


# ==========================================================
# 6. Main
# ==========================================================
def main(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    if getattr(args, "log_path", None):
        os.makedirs(os.path.dirname(args.log_path) or ".", exist_ok=True)
        log_fh = open(args.log_path, "w", encoding="utf-8")
        sys.stdout = Tee(sys.__stdout__, log_fh)
        sys.stderr = Tee(sys.__stderr__, log_fh)
        print(f"[Log] Writing log to: {args.log_path}")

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

    print("[Data] Building Sequences...")
    v_train_full = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")
    v_val = preprocessor.build_vehicle_sequences(df_va_oper, df_va_spec, df_va_labels, mode="val")
    v_test = preprocessor.build_vehicle_sequences(df_te_oper, df_te_spec, df_te_labels, mode="test")

    # ======================================================
    # 【修复重点 1】: 先划分数据集，再计算分位数
    # ======================================================
    print("[Data] Splitting by Vehicle ID (Group Split)...")
    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)

    # 得到真正的训练集 v_tr
    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val_int = [v for v in v_train_full if v["vid"] in val_vids]

    # ======================================================
    # 【修复重点 2】: 仅基于训练集 v_tr 计算分箱边界
    # ======================================================
    print("[Preproc] Calculating Quantile Bin Edges based on TRAIN Failures ONLY...")
    T_list = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in v_tr]
    global_T_max = float(max(T_list)) if T_list else 100.0

    failure_times = [
        float(v['tte'])
        for v in v_tr  # <--- 使用 v_tr 而非 v_train_full
        if int(v.get('repair_flag', 0)) == 1
    ]

    if len(failure_times) < args.num_surv_bins * 2:
        print("⚠️ Warning: Not enough failure samples in train set, fallback to linear binning.")
        global_bin_edges = np.linspace(0, global_T_max, args.num_surv_bins + 1)
    else:
        q_steps = np.linspace(0, 100, args.num_surv_bins + 1)
        global_bin_edges = np.percentile(failure_times, q_steps)

    global_bin_edges[0] = 0.0
    global_bin_edges[-1] = max(global_bin_edges[-1], global_T_max) + 1e-3
    global_bin_edges = np.unique(global_bin_edges)
    global_bin_edges.sort()

    real_num_bins = len(global_bin_edges) - 1
    print(f"  > Generated {real_num_bins} bins (No Leakage).")

    # ======================================================
    # 保存状态 & 创建 DataLoader
    # ======================================================
    if args.save_path:
        base_dir = os.path.dirname(args.save_path)
        preproc_path = os.path.join(base_dir, f"scania_preproc_quant_{args.num_surv_bins}.pt")
        preproc_state = {
            "bin_edges": global_bin_edges,
            "num_surv_bins": real_num_bins,
            "T_max": float(global_T_max),
            "diff_scaler": preprocessor.diff_scaler,
            "spec_vocab": preprocessor.spec_vocab,
        }
        if hasattr(preprocessor.diff_scaler, "mean_"):
            preproc_state["diff_scaler_mean"] = preprocessor.diff_scaler.mean_
            preproc_state["diff_scaler_scale"] = preprocessor.diff_scaler.scale_
        torch.save(preproc_state, preproc_path)
        print(f"[Save] Preprocessor state saved to {preproc_path}")

    def create_loader(v_list, mode, sampler=None):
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
            sampler=sampler,
            shuffle=(sampler is None and mode == "train"),
            collate_fn=transformer_collate_fn_surv,
            num_workers=args.num_workers,
            drop_last=False,
        )

    # Weighted sampler based on v_tr
    train_flags = np.array([int(v.get("repair_flag", 0)) for v in v_tr], dtype=np.int64)
    weights = np.ones_like(train_flags, dtype=np.float32)
    if (train_flags == 1).sum() > 0:
        weights[train_flags == 1] *= float(args.pos_weight)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)

    loader_tr = create_loader(v_tr, "train", sampler=None)
    loader_val_int = create_loader(v_val_int, "val", sampler=None)

    # ======================================================
    # Model Init
    # ======================================================
    X0_np, _ = preprocessor.build_patches(v_train_full[0]["seq"])
    input_dim = int(X0_np.shape[1] * X0_np.shape[2])

    def _n_patches(vv):
        X_np, _ = preprocessor.build_patches(vv["seq"])
        return int(X_np.shape[0])

    global_max_len = max(_n_patches(v) for v in (v_train_full + v_val + v_test)) if v_train_full else 32

    if args.backbone == "patchtst":
        model = PatchTSTSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    elif args.backbone == "timesnet":
        model = TimesNetSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    elif args.backbone == "itransformer":
        model = iTransformerSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    else:
        raise ValueError(f"Unknown backbone: {args.backbone}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"[Train] Start training {args.backbone} with {real_num_bins} Quantile Bins...")
    best_c = -1.0
    patience = 10
    counter = 0

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader_tr, optimizer, discrete_survival_nll, device, epoch)

        scheduler.step()

        # [Eval] Using corrected evaluation function
        c_index = evaluate_metrics(model, loader_val_int, device, mode="Val-Int")

        if c_index > best_c:
            best_c = c_index
            counter = 0
            os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
            print(f"--> [Save] Best Model (C: {best_c:.4f}) saved.")
        else:
            counter += 1
            if counter >= patience:
                print("Early Stopping.")
                break

    if log_fh is not None: log_fh.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_oper", type=str, required=True)
    p.add_argument("--train_tte", type=str, required=True)
    p.add_argument("--train_spec", type=str, required=True)
    p.add_argument("--val_oper", type=str, required=True)
    p.add_argument("--val_spec", type=str, required=True)
    p.add_argument("--val_labels", type=str, required=True)
    p.add_argument("--test_oper", type=str, required=True)
    p.add_argument("--test_spec", type=str, required=True)
    p.add_argument("--test_labels", type=str, required=True)
    p.add_argument("--save_path", type=str, default="checkpoints/scania_best.pt")
    p.add_argument("--log_path", type=str, default="")

    p.add_argument("--backbone", type=str, default="timesnet", choices=["patchtst", "timesnet", "itransformer"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-2)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)

    p.add_argument("--num_surv_bins", type=int, default=30)
    p.add_argument("--rformer_win_len", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--label_mode", type=str, default="absolute")
    p.add_argument("--use_snapshot_aug", action="store_true")
    p.add_argument("--pos_weight", type=float, default=3.0)

    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--num_kernels", type=int, default=6)
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--freq", type=str, default="h")

    args = p.parse_args()

    if not args.log_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.dirname(args.save_path) or "."
        base_name = os.path.splitext(os.path.basename(args.save_path))[0]
        args.log_path = os.path.join(base_dir, f"{base_name}_{ts}.log")

    main(args)
