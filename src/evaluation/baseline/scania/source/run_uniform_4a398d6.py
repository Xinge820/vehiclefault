# run_scania4ml.py
# 对比实验脚本：支持 TimesNet / PatchTST / iTransformer / DDH / RSF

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
#
# from lossfunction import discrete_survival_nll_pure as discrete_survival_nll

# ==========================================================
# 目的：避免 sigmoid 极端饱和后出现 log(0) -> -inf，导致 loss=inf/NaN。
# log(sigmoid(x))     = -softplus(-x)
# log(1 - sigmoid(x)) = -softplus(x)
# ==========================================================
def discrete_survival_nll(logits: torch.Tensor, time_idx: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Discrete-time hazard NLL.

    logits: (B, K)
    time_idx: (B,) in [0, K-1]
    delta: (B,) in {0,1}  1=event, 0=censored

    Likelihood:
      event at t:  Π_{k < t}(1-h_k) * h_t
      censored t:  Π_{k <= t}(1-h_k)
    where h_k = sigmoid(logit_k)
    """
    if logits.dim() != 2:
        raise RuntimeError(f"Expected logits as (B,K), got {tuple(logits.shape)}")

    B, K = logits.shape
    idx = time_idx.long().clamp(min=0, max=K - 1)
    delta = delta.to(dtype=logits.dtype).view(-1)

    # stable log-probs
    log_h = -F.softplus(-logits)   # log(sigmoid)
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
    # censored: s_before + log_1mh_t  (== sum_{k<=t} log(1-h_k))
    loglik = s_before + delta * log_h_t + (1.0 - delta) * log_1mh_t

    return (-loglik).mean()

from models import PatchTST, TimesNet, iTransformer, ddh
from models.rsf import RandomSurvivalForest

#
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


class ScaniaSurvivalDataset(Dataset):

    def __init__(
        self,
        vehicles_list,
        num_surv_bins: int,
        preprocessor: ScaniaTransformerPreprocessor,
        mode: str = "train",
        T_max: float | None = None,
    ):
        self.items = []
        self.num_bins = int(num_surv_bins)
        self.mode = str(mode)

        if T_max is None:
            raise ValueError("T_max must be provided.")
        self.T_max = float(T_max)

        # 与主线一致：每个数据集共享同一套 bin_edges
        self.bin_edges = np.linspace(0.0, self.T_max, self.num_bins + 1).astype(np.float32)

        for v in vehicles_list:
            seq = v["seq"]
            T_obs = int(v.get("T_observed", len(seq)))

            repair_flag = int(v.get("repair_flag", 0))
            tte = v.get("tte", None)

            # run_scania_sur 对齐：Y 不看 repair_flag，delta 看 repair_flag
            Y = float(tte) if tte is not None else float(T_obs)
            delta = 1.0 if repair_flag == 1 else 0.0

            # run_scania_sur 对齐：下界=1，上界=T_max
            Y_clip = max(1.0, min(Y, self.T_max))
            time_idx = int(np.digitize(Y_clip, self.bin_edges) - 1)
            time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

            # build_patches 输出: X_np [N, C, P], M_v [N]
            X_np, M_v = preprocessor.build_patches(seq)

            # build_patches 输出: X_np [N, C, P], M_v [N]
            if X_np.ndim != 3:
                raise RuntimeError(f"Expected build_patches to return [N,C,P], got {X_np.shape}")
            Np, Cn, Pn = X_np.shape


            inner_pad = (X_np == PAD_VALUE)
            if inner_pad.any():
                X_np = X_np.copy()
                X_np[inner_pad] = 0.0

            # pad_patch[i]=True 表示第 i 个 patch 完全没有任何有效值（全是 padding）
            # 注意：我们已经把 PAD_VALUE -> 0，因此这里应以“原始是否全 PAD”来判断。
            # 由于 inner_pad 已经覆盖了 PAD 的位置，等价判断为：该 patch 是否全为 0。
            pad_patch = np.all(X_np == 0.0, axis=(1, 2))

            # 统一 mask 语义：1=valid, 0=pad（与 run_scania_sur 的 padding_mask 语义对齐）
            if M_v is None:
                M_v = (~pad_patch).astype(np.int64)
            else:
                M_v = np.asarray(M_v).astype(np.int64).reshape(-1)
                if M_v.shape[0] != Np:
                    raise RuntimeError(f"Expected M_v to be [N], got {M_v.shape} for N={Np}")
                # 若 preprocessor 给的 M_v 与 PAD 判定冲突，以 PAD 判定为准（对齐语义，不是数值防护）
                M_v = (~pad_patch).astype(np.int64)

            # 展平每个 patch 的 (C,P) -> feature 维，得到 [N, C_flat]
            X_np = X_np.reshape(Np, Cn * Pn)

            if (M_v == 0).any():
                X_np[M_v == 0, :] = 0.0

            # 这里不做 nan/inf 修复，直接暴露问题
            self.items.append(
                (
                    torch.from_numpy(X_np.astype(np.float32)),  # X: [N, C_flat]
                    torch.from_numpy(M_v.astype(np.int64)),
                    torch.tensor(time_idx, dtype=torch.long),
                    torch.tensor(delta, dtype=torch.float32),
                    torch.tensor(int(v.get("vid", 0)), dtype=torch.long),
                    torch.tensor(Y, dtype=torch.float32),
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
# 4. Models（baseline）
# ==========================================================
class PatchTSTSurvModel(nn.Module):
    def __init__(self, args, input_dim, seq_len, num_bins):
        super().__init__()
        ts_args = SimpleNamespace(
            task_name="classification", seq_len=seq_len, pred_len=1,
            enc_in=input_dim, num_class=num_bins,
            d_model=args.d_model, n_heads=args.n_heads, e_layers=args.e_layers,
            d_ff=args.d_ff, dropout=args.dropout, factor=3, activation="gelu",
            # 你这里的 X 已经是 preprocessor.build_patches 后的“patch 序列”(L=patch个数)，
            # 不能再让 PatchTST 在时间维上二次 patch，否则会把 32 个 patch 再切成 2 个大 patch，几何完全错。
            # 因此这里设 patch_len=stride=1，相当于关闭 PatchTST 内部 patching。
            patch_len=1, stride=1,
            padding_patch="end",
        )
        self.backbone = PatchTST.Model(ts_args).float()

    def forward(self, X, padding_mask=None):
        if padding_mask is not None:
            X = X * padding_mask.unsqueeze(-1).to(dtype=X.dtype)
        logits = self.backbone(X, None, None, None)
        if logits.dim() == 3:
            logits = logits.squeeze(1)
        return {"hazard_logits": logits}


class TimesNetSurvModel(nn.Module):
    """
    注意：TimesNet 的 classification 分支会用 x_mark_enc 作为逐时刻 gating。
    我们这里直接把 patch 级 padding_mask (1=valid,0=pad) 当作 x_mark_enc 传入。
    """
    def __init__(self, args, input_dim, seq_len, num_bins):
        super().__init__()
        ts_args = SimpleNamespace(
            task_name="classification",
            seq_len=seq_len,
            label_len=0,
            pred_len=0,
            enc_in=input_dim,
            c_out=input_dim,
            num_class=num_bins,
            d_model=args.d_model,
            d_ff=args.d_ff,
            e_layers=args.e_layers,
            top_k=args.top_k,
            num_kernels=args.num_kernels,
            dropout=args.dropout,
            embed=args.embed,
            freq=args.freq,
        )
        self.backbone = TimesNet.Model(ts_args).float()

    def forward(self, X, padding_mask=None):
        # TimesNet 的 classification 分支会执行：output = output * x_mark_enc.unsqueeze(-1)
        # ⚠️不要把 padding_mask 直接当作 x_mark_enc 传入：这会把“有效长度/缺失形状”泄露给模型，
        # 使得 C-index 可能虚高。
        # 合理方案：
        #   - 输入端仍然用 padding_mask 把 pad 位置置零（不让其提供数值信息）
        #   - x_mark_enc 传入全 1（常数 gating），避免携带任何“长度/位置”信息
        x_mark_enc = None
        if padding_mask is not None:
            pm = padding_mask.to(dtype=X.dtype)
            X = X * pm.unsqueeze(-1)
            # constant (no-leak) mark features for TimesNet gating
            x_mark_enc = torch.ones_like(padding_mask, dtype=X.dtype, device=X.device)

        logits = self.backbone(X, x_mark_enc, None, None)
        return {"hazard_logits": logits}


class iTransformerSurvModel(nn.Module):
    def __init__(self, args, input_dim, seq_len, num_bins):
        super().__init__()
        configs = SimpleNamespace(
            task_name="classification",
            seq_len=seq_len,
            pred_len=0,
            enc_in=input_dim,
            num_class=num_bins,
            d_model=args.d_model,
            n_heads=args.n_heads,
            e_layers=args.e_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            embed=args.embed,
            freq=args.freq,
            factor=3,
            activation="gelu",
        )
        self.backbone = iTransformer.Model(configs).float()

    def forward(self, X, padding_mask=None):
        if padding_mask is not None:
            X = X * padding_mask.unsqueeze(-1).to(dtype=X.dtype)
        logits = self.backbone(X, None, None, None)
        return {"hazard_logits": logits}


# ==========================================================
# 5. Train / Eval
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

        # 形状与数值检查（不做数值防护，只是暴露问题）
        assert_finite("hazard_logits", logits)

        loss = criterion(logits, time_idx, delta)

        # 一旦出现 NaN/Inf，打印关键信息后直接报错，方便定位
        if not torch.isfinite(loss).all():
            with torch.no_grad():
                print("[NaN/Inf Detected] loss is non-finite")
                print(f"  logits: min={logits.min().item():.4e}, max={logits.max().item():.4e}, mean={logits.mean().item():.4e}")
                print(f"  xb:     min={xb.min().item():.4e}, max={xb.max().item():.4e}, mean={xb.mean().item():.4e}")
                print(f"  xb(|x|>50) ratio: {((xb.abs() > 50).float().mean().item()):.4f}")
                valid_ratio = maskb.float().mean().item() if maskb.numel() > 0 else 0.0
                print(f"  mask(valid ratio): {valid_ratio:.4f}")
                print(f"  time_idx: min={time_idx.min().item()}, max={time_idx.max().item()} | delta: mean={delta.float().mean().item():.4f}")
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

    # 与 Dataset 的离散化一致：用 bin centers 做时间网格
    T_max = float(getattr(loader.dataset, "T_max", loader.dataset.num_bins))
    K = int(getattr(loader.dataset, "num_bins", None) or getattr(loader.dataset, "num_bins", 0) or 0)
    if K <= 0:
        # 兜底：用模型输出的 K
        K = None

    for xb, maskb, _, delta, _, Y_target in tqdm(loader, desc=f"Eval {mode}"):
        xb = xb.to(device)
        maskb = maskb.to(device)

        out = model(xb, padding_mask=maskb)
        logits = out["hazard_logits"]
        assert_finite("hazard_logits(eval)", logits)

        # -------- 正确的离散生存分布（不做条件归一化；用 softplus 等价式避免 log(0)） --------
        # log h      = log(sigmoid(logit))     = -softplus(-logit)
        # log(1 - h) = log(1 - sigmoid(logit)) = -softplus(logit)
        log_h = -F.softplus(-logits)   # (B,K)
        log_1mh = -F.softplus(logits)  # (B,K)

        # log S_k = sum_{j<=k} log(1-h_j)
        log_S_all = torch.cumsum(log_1mh, dim=1)                       # (B,K)

        # log f_k = log S_{k-1} + log h_k
        pad0 = torch.zeros(logits.size(0), 1, device=device, dtype=logits.dtype)
        log_S_prev = torch.cat([pad0, log_S_all[:, :-1]], dim=1)        # (B,K)
        log_f = log_S_prev + log_h                                      # (B,K)

        f_prob = torch.exp(log_f)                                       # (B,K)
        assert_finite("f_prob", f_prob)

        # 时间网格：bin centers（0..T_max 均匀 bins）
        K_out = f_prob.shape[1]
        dt = T_max / float(K_out)
        time_grid = (torch.arange(K_out, device=device, dtype=f_prob.dtype) + 0.5) * dt

        # 尾部生存质量：S_last = exp(log S_last)
        S_last = torch.exp(log_S_all[:, -1])                            # (B,)

        # 期望时间：E[T] = Σ f_k * t_k + S_last * T_max
        E_T = (f_prob * time_grid.unsqueeze(0)).sum(dim=1) + S_last * T_max

        # 风险分数：越早故障风险越高 => 用 -E[T]
        risk = -E_T

        all_time.append(Y_target.cpu())
        all_event.append(delta.cpu())
        all_risk.append(risk.detach().cpu())

    times = torch.cat(all_time).numpy()
    events = torch.cat(all_event).numpy().astype(int)
    risks = torch.cat(all_risk).numpy()

    # C-index（对齐 run_scania_sur 的实现：只以 event==1 的样本为 i，且只比较 time[j] > time[i]）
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
            if event[i] != 1:
                continue
            for j in range(n):
                if time[j] <= time[i]:
                    continue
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
# 6. Main
# ==========================================================
def main(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    # -------- Logging (tee stdout) --------
    log_fh = None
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

    # 预处理：只调用你封装好的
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

    # 固定长度：对齐各模型输入（这里的 seq_len 指 patch 的数量，而不是 raw 序列长度）
    def _n_patches(vv):
        X_np, _ = preprocessor.build_patches(vv["seq"])
        return int(X_np.shape[0])

    global_max_len = max(_n_patches(v) for v in (v_train_full + v_val + v_test)) if v_train_full else 32

    # T_max：与 run_scania_sur 对齐：训练集里 tte 存在就用 tte，否则用 T_observed/len(seq)
    T_list = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in v_train_full]
    global_T_max = float(max(T_list)) if T_list else 100.0
    print(f"[Config] Fixed Seq Len: {global_max_len}, T_max: {global_T_max:.1f}, label_mode={args.label_mode}")

    # ==============================
    # 防止泄露：按 vehicle_id 切分训练集内部验证
    # ==============================
    print("[Data] Splitting by Vehicle ID (Group Split)...")
    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)

    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val_int = [v for v in v_train_full if v["vid"] in val_vids]

    print(f"  > Total Trucks: {len(all_vids)}")
    print(f"  > Train Trucks: {len(train_vids)} | Samples: {len(v_tr)}")
    print(f"  > Val   Trucks: {len(val_vids)}   | Samples: {len(v_val_int)}")

    def create_loader(v_list, mode, sampler=None, augment=False):
        ds = ScaniaSurvivalDataset(
            v_list,
            num_surv_bins=args.num_surv_bins,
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

    # Weighted sampler（只对 train；验证不采样）
    train_flags = np.array([int(v.get("repair_flag", 0)) for v in v_tr], dtype=np.int64)
    weights = np.ones_like(train_flags, dtype=np.float32)
    if (train_flags == 1).sum() > 0:
        weights[train_flags == 1] *= float(args.pos_weight)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)

    # 注意：只有当 use_snapshot_aug=True 且 label_mode=remaining 时，训练语义才是“剩余时间”
    loader_tr = create_loader(v_tr, "train", sampler=sampler, augment=args.use_snapshot_aug)
    loader_val_int = create_loader(v_val_int, "val", sampler=None, augment=False)

    # ==============================
    # RSF 分支
    # ==============================
    if args.backbone == "rsf":
        print("[Model] Selected Backbone: RSF (Random Survival Forest)")
        train_eval_rsf(args, loader_tr, loader_val_int)

        if args.save_path:
            prep_path = os.path.join(os.path.dirname(args.save_path), "preprocessor.pkl")
            joblib.dump(preprocessor, prep_path)
            print(f"[Deploy] Preprocessor saved to {prep_path}")
        return

    # ==============================
    # DL 分支
    # ==============================
    X0_np, _ = preprocessor.build_patches(v_train_full[0]["seq"])
    if X0_np.ndim != 3:
        raise RuntimeError(f"Expected build_patches to return [N,C,P], got {X0_np.shape}")
    #  模型输入 feature 维：每个 patch 的 (C,P) 展平成 C_flat
    input_dim = int(X0_np.shape[1] * X0_np.shape[2])

    if args.backbone == "patchtst":
        model = PatchTSTSurvModel(args, input_dim, global_max_len, args.num_surv_bins).to(device)
    elif args.backbone == "timesnet":
        model = TimesNetSurvModel(args, input_dim, global_max_len, args.num_surv_bins).to(device)
    elif args.backbone == "itransformer":
        model = iTransformerSurvModel(args, input_dim, global_max_len, args.num_surv_bins).to(device)
    elif args.backbone == "ddh":
        model = DynamicDeepHitSurvModel(args, input_dim, global_max_len, args.num_surv_bins).to(device)
    else:
        raise ValueError(f"Unknown backbone: {args.backbone}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"[Train] Start training {args.backbone} on {args.device}...")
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

            prep_path = os.path.join(os.path.dirname(args.save_path), "preprocessor.pkl")
            joblib.dump(preprocessor, prep_path)

            print(f"--> [Save] Best Model (C: {best_c:.4f}) saved.")
        else:
            counter += 1
            if counter >= patience:
                print("Early Stopping.")
                break

    # ==============================
    # Final: load best checkpoint and report metrics (same style as other scripts)
    # ==============================
    if args.save_path and os.path.exists(args.save_path):
        print("\n[Final] Loading best checkpoint and evaluating...")
        state = torch.load(args.save_path, map_location=device)
        model.load_state_dict(state)

        c_best_val_int = evaluate_c_index_only(model, loader_val_int, device, mode="Val-Int(Best)")
        print("-" * 40)
        print(f"[Final Summary] Best C-index on Val-Int: {c_best_val_int:.4f}")
        print(f"[Final Summary] Checkpoint: {args.save_path}")
        print("-" * 40)
    else:
        print("\n[Final] No checkpoint found; skip final evaluation.")

    # -------- Close log file --------
    if log_fh is not None:
        log_fh.close()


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
    p.add_argument("--log_path", type=str, default="",
                   help="Write console output to this .log file as well (tee stdout).")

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

    p.add_argument("--label_mode", type=str, default="absolute",
                   choices=["absolute", "remaining"],
                   help="absolute: align with run_scania_sur; remaining: snapshot remaining-time training")

    # Random Snapshot Aug（只有在 label_mode=remaining 时才建议开启）
    p.add_argument("--use_snapshot_aug", action="store_true",
                   help="Enable random snapshot truncation in training.")
    p.add_argument("--min_history", type=int, default=8,
                   help="Minimum observed history length before allowing random snapshot cut.")
    p.add_argument("--pos_weight", type=float, default=3.0,
                   help="Positive event oversampling weight for WeightedRandomSampler.")

    # RSF Params
    p.add_argument("--rsf_trees", type=int, default=500)
    p.add_argument("--rsf_min_samples_leaf", type=int, default=5)
    p.add_argument("--rsf_min_samples_split", type=int, default=15)
    p.add_argument("--rsf_max_features", type=str, default="sqrt")
    p.add_argument("--rsf_n_jobs", type=int, default=-1)

    # TimesNet Params
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--num_kernels", type=int, default=6)
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--freq", type=str, default="h")

    args = p.parse_args()

    # If user doesn't specify --log_path, create a timestamped log next to save_path
    if not args.log_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.dirname(args.save_path) or "."
        base_name = os.path.splitext(os.path.basename(args.save_path))[0]
        args.log_path = os.path.join(base_dir, f"{base_name}_{ts}.log")

    main(args)