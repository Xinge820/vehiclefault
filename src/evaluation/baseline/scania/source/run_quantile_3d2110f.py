# run_scania4ml.py
# 对比实验脚本：支持 TimesNet / PatchTST / iTransformer / DDH / RSF
# Update: 集成 Quantile Binning (分位数分箱) 以提升长尾分布下的预测能力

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
import joblib

# 只调用你封装好的预处理器
from data_provider.preprocess_scania4class import ScaniaTransformerPreprocessor


# ==========================================================
# Loss Function
# ==========================================================
def discrete_survival_nll(logits: torch.Tensor, time_idx: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Discrete-time hazard NLL."""
    if logits.dim() != 2:
        raise RuntimeError(f"Expected logits as (B,K), got {tuple(logits.shape)}")

    B, K = logits.shape
    idx = time_idx.long().clamp(min=0, max=K - 1)
    delta = delta.to(dtype=logits.dtype).view(-1)

    # stable log-probs
    log_h = -F.softplus(-logits)  # log(sigmoid)
    log_1mh = -F.softplus(logits)  # log(1-sigmoid)

    # prefix sums of log(1-h)
    cumsum_log_1mh = torch.cumsum(log_1mh, dim=1)  # (B,K)

    # sum_{k < t} log(1-h_k)
    idxm1 = (idx - 1).clamp(min=0)
    s_before = cumsum_log_1mh.gather(1, idxm1.view(B, 1)).view(-1)
    s_before = torch.where(idx > 0, s_before, torch.zeros_like(s_before))

    # log(h_t) / log(1-h_t)
    log_h_t = log_h.gather(1, idx.view(B, 1)).view(-1)
    log_1mh_t = log_1mh.gather(1, idx.view(B, 1)).view(-1)

    # event: s_before + log_h_t
    # censored: s_before + log_1mh_t
    loglik = s_before + delta * log_h_t + (1.0 - delta) * log_1mh_t

    return (-loglik).mean()


from models import PatchTST, TimesNet, iTransformer, ddh
from models.rsf import RandomSurvivalForest

# 与主线对齐：padding 值必须是 -99.0
PAD_VALUE = -99.0


# ==========================================================
# 1. Utilities
# ==========================================================
class Tee:
    """Duplicate stdout to both console and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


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
# 2. Dataset Class (Updated for External Bin Edges)
# ==========================================================
class ScaniaSurvivalDataset(Dataset):

    def __init__(
            self,
            vehicles_list,
            bin_edges: np.ndarray,  # 【修改点】接收外部传入的 bin_edges
            preprocessor: ScaniaTransformerPreprocessor,
            mode: str = "train",
            T_max: float | None = None,
    ):
        self.items = []
        # bin_edges 必须是递增的
        self.bin_edges = bin_edges
        self.num_bins = len(bin_edges) - 1
        self.mode = str(mode)

        if T_max is None:
            raise ValueError("T_max must be provided.")
        self.T_max = float(T_max)

        for v in vehicles_list:
            seq = v["seq"]
            T_obs = int(v.get("T_observed", len(seq)))

            repair_flag = int(v.get("repair_flag", 0))
            tte = v.get("tte", None)

            # Y 不看 repair_flag，delta 看 repair_flag
            Y = float(tte) if tte is not None else float(T_obs)
            delta = 1.0 if repair_flag == 1 else 0.0

            # 下界=1，上界=T_max
            Y_clip = max(1e-5, min(Y, self.T_max))

            # 【核心】使用传入的 bin_edges 进行查找
            # searchsorted(side='right') - 1 等价于 digitize - 1，但处理边界更稳
            time_idx = np.searchsorted(self.bin_edges, Y_clip, side='right') - 1
            time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

            # build_patches
            X_np, M_v = preprocessor.build_patches(seq)

            if X_np.ndim != 3:
                raise RuntimeError(f"Expected build_patches to return [N,C,P], got {X_np.shape}")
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

            # 展平
            X_np = X_np.reshape(Np, Cn * Pn)

            if (M_v == 0).any():
                X_np[M_v == 0, :] = 0.0

            self.items.append(
                (
                    torch.from_numpy(X_np.astype(np.float32)),  # X
                    torch.from_numpy(M_v.astype(np.int64)),  # Mask
                    torch.tensor(time_idx, dtype=torch.long),  # Time Index
                    torch.tensor(delta, dtype=torch.float32),  # Event
                    torch.tensor(int(v.get("vid", 0)), dtype=torch.long),
                    torch.tensor(Y, dtype=torch.float32),  # Raw Time
                )
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def transformer_collate_fn_surv(batch):
    X, M, T, D, V, Y = zip(*batch)
    return (
        torch.stack(X).float(),
        torch.stack(M).long(),
        torch.stack(T).long(),
        torch.stack(D).float(),
        torch.stack(V).long(),
        torch.stack(Y).float(),
    )


# ==========================================================
# 3. Models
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
            embed=args.embed, freq=args.freq,
            factor=3, activation="gelu",
        )
        self.backbone = iTransformer.Model(configs).float()

    def forward(self, X, padding_mask=None):
        if padding_mask is not None:
            X = X * padding_mask.unsqueeze(-1).to(dtype=X.dtype)
        logits = self.backbone(X, None, None, None)
        return {"hazard_logits": logits}


# ==========================================================
# 4. Train / Eval
# ==========================================================
def train_one_epoch(model, loader, optimizer, criterion, device, epoch: int):
    model.train()
    losses = []
    pbar = tqdm(loader, desc=f"Train Ep {epoch}")

    for xb, maskb, time_idx, delta, _, _ in pbar:
        xb = xb.to(device)
        maskb = maskb.to(device)
        time_idx = time_idx.to(device)
        delta = delta.to(device)

        optimizer.zero_grad(set_to_none=True)

        out = model(xb, padding_mask=maskb)
        logits = out["hazard_logits"]

        loss = criterion(logits, time_idx, delta)

        if not torch.isfinite(loss).all():
            raise RuntimeError("[NaN/Inf Detected] loss has non-finite values.")

        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate_c_index_only(model, loader, device, mode="val"):
    model.eval()
    all_time, all_event, all_risk = [], [], []

    # 从 Dataset 获取 bin_edges
    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()
    T_max = float(loader.dataset.T_max)

    for xb, maskb, _, delta, _, Y_target in tqdm(loader, desc=f"Eval {mode}"):
        xb = xb.to(device)
        maskb = maskb.to(device)

        out = model(xb, padding_mask=maskb)
        logits = out["hazard_logits"]

        log_h = -F.softplus(-logits)
        log_1mh = -F.softplus(logits)
        log_S_all = torch.cumsum(log_1mh, dim=1)

        pad0 = torch.zeros(logits.size(0), 1, device=device, dtype=logits.dtype)
        log_S_prev = torch.cat([pad0, log_S_all[:, :-1]], dim=1)
        log_f = log_S_prev + log_h
        f_prob = torch.exp(log_f)

        # Unconditional Expected Time E[T]
        S_last = torch.exp(log_S_all[:, -1])
        E_T = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1) + S_last * T_max
        risk = -E_T

        all_time.append(Y_target.cpu())
        all_event.append(delta.cpu())
        all_risk.append(risk.detach().cpu())

    times = torch.cat(all_time).numpy()
    events = torch.cat(all_event).numpy().astype(int)
    risks = torch.cat(all_risk).numpy()

    def concordance_index(risk, time, event, max_samples=3000):
        n = len(risk)
        idx = np.arange(n)
        if n > max_samples:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=max_samples, replace=False)
            risk, time, event = risk[idx], time[idx], event[idx]
            n = len(risk)
        num, den = 0.0, 0.0
        for i in range(n):
            if event[i] != 1: continue
            for j in range(n):
                if time[j] <= time[i]: continue
                den += 1.0
                if risk[i] > risk[j]:
                    num += 1.0
                elif risk[i] == risk[j]:
                    num += 0.5
        return num / den if den > 0 else float("nan")

    cidx = concordance_index(risks, times, events)
    print(f"[{mode}] C-index: {cidx:.4f} | Samples: {len(times)}")
    return cidx


# ==========================================================
# 5. Main Process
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

    # T_max Calculation
    T_list = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in v_train_full]
    global_T_max = float(max(T_list)) if T_list else 100.0

    # ======================================================
    # 【核心升级】使用分位数分箱 (Quantile Binning)
    # ======================================================
    print("[Preproc] Calculating Quantile Bin Edges based on Failures...")
    failure_times = [
        float(v['tte'])
        for v in v_train_full
        if int(v.get('repair_flag', 0)) == 1
    ]

    if len(failure_times) < args.num_surv_bins * 2:
        print("⚠️ Warning: Not enough failure samples, fallback to linear binning.")
        global_bin_edges = np.linspace(0, global_T_max, args.num_surv_bins + 1)
    else:
        # 分位数分箱
        q_steps = np.linspace(0, 100, args.num_surv_bins + 1)
        global_bin_edges = np.percentile(failure_times, q_steps)

    # 边界修正
    global_bin_edges[0] = 0.0
    global_bin_edges[-1] = max(global_bin_edges[-1], global_T_max) + 1e-3
    global_bin_edges = np.unique(global_bin_edges)
    global_bin_edges.sort()

    real_num_bins = len(global_bin_edges) - 1
    print(f"  > Generated {real_num_bins} bins.")
    print(f"  > Edges: {global_bin_edges}")

    # ======================================================
    # 【核心升级】保存完整的预处理状态 (State Dict)
    # ======================================================
    # 这样 eval4downstream.py 才能正确加载分箱信息
    if args.save_path:
        base_dir = os.path.dirname(args.save_path)
        # 兼容旧逻辑，生成一个专属的 preproc 文件
        preproc_path = os.path.join(base_dir, f"scania_preproc_quant_{args.num_surv_bins}.pt")

        preproc_state = {
            "bin_edges": global_bin_edges,  # 保存这把尺子！
            "num_surv_bins": real_num_bins,
            "T_max": float(global_T_max),
            "diff_scaler": preprocessor.diff_scaler,  # 保存 Scaler
            "spec_vocab": preprocessor.spec_vocab,
        }

        # 额外保存 sklearn scaler 的 mean/scale (防止 pickle 版本问题)
        if hasattr(preprocessor.diff_scaler, "mean_"):
            preproc_state["diff_scaler_mean"] = preprocessor.diff_scaler.mean_
            preproc_state["diff_scaler_scale"] = preprocessor.diff_scaler.scale_

        torch.save(preproc_state, preproc_path)
        print(f"[Save] Preprocessor state saved to {preproc_path}")
        print("       (Please use this path for --preproc_state in eval script)")

    # ======================================================
    # 数据集分割与 Loader
    # ======================================================
    print("[Data] Splitting by Vehicle ID (Group Split)...")
    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)
    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val_int = [v for v in v_train_full if v["vid"] in val_vids]

    def create_loader(v_list, mode, sampler=None):
        ds = ScaniaSurvivalDataset(
            v_list,
            bin_edges=global_bin_edges,  # 传入计算好的 bin_edges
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

    # Weighted sampler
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
    input_dim = int(X0_np.shape[1] * X0_np.shape[2])  # Flatten dim

    # 固定长度：Patch count
    def _n_patches(vv):
        X_np, _ = preprocessor.build_patches(vv["seq"])
        return int(X_np.shape[0])

    global_max_len = max(_n_patches(v) for v in (v_train_full + v_val + v_test)) if v_train_full else 32

    # 注意：传入 real_num_bins
    if args.backbone == "patchtst":
        model = PatchTSTSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    elif args.backbone == "timesnet":
        model = TimesNetSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    elif args.backbone == "itransformer":
        model = iTransformerSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    elif args.backbone == "ddh":
        model = DynamicDeepHitSurvModel(args, input_dim, global_max_len, real_num_bins).to(device)
    else:
        raise ValueError(f"Unknown backbone: {args.backbone}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"[Train] Start training {args.backbone} with {real_num_bins} Quantile Bins...")
    best_c = -1.0
    patience = args.patience
    counter = 0

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(model, loader_tr, optimizer, discrete_survival_nll, device, epoch)
        print(f"  >> [Train] Epoch {epoch} Average Loss: {avg_loss:.4f}")

        scheduler.step()

        c_index = evaluate_c_index_only(model, loader_val_int, device, mode="Val-Int")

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

    # Close log
    if log_fh is not None: log_fh.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Paths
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

    # Model
    p.add_argument("--backbone", type=str, default="timesnet",
                   choices=["patchtst", "timesnet", "rsf", "itransformer", "ddh"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-2)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)

    # Task
    p.add_argument("--num_surv_bins", type=int, default=30)
    p.add_argument("--rformer_win_len", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--label_mode", type=str, default="absolute")
    p.add_argument("--use_snapshot_aug", action="store_true")
    p.add_argument("--pos_weight", type=float, default=3.0)

    # TimesNet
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