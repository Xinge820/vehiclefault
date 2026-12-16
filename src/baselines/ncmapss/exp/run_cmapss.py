# run_ncmapss_rul_baselines.py
# ==========================================================
# 目的：
#   - 在 N-CMAPSS DS02 的 unit-level split 上跑 RUL 回归 baseline
#   - 修复 1: 补全 configs.label_len 防止 AttributeError
#   - 修复 2: 绕过 TimesNet/iTransformer 原生分类头，使用自定义 RUL Head
#   - 修复 3: 将 (B,N,C,P) 还原为 (B, L, C) 以利用时序依赖
#
# 关键修复（你现在最需要的）：
#   - preprocess_pipeline 的 train_units 必须与脚本里的 train_units 完全一致，否则统计错配/“老样子”
# ==========================================================

from __future__ import annotations

import argparse
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import optim
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from types import SimpleNamespace as _SNS

# ====== N-CMAPSS 预处理 ======
# 请确保 data_provider 文件夹在 python path 下
from data_provider.preprocess_cmapss import preprocess_pipeline, PAD_VALUE

# ====== Baseline backbones (Time-Series-Library) ======
from models import PatchTST, TimesNet, iTransformer, TimeMixer

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ==========================================================
# 1) Utils
# ==========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def nasa_score(errors: np.ndarray):
    """
    NASA score: 对“高估RUL(>0)”惩罚更重，对“低估RUL(<0)”惩罚相对轻
    """
    e = errors
    s = np.empty_like(e, dtype=np.float64)
    neg = e < 0
    s[neg] = np.exp((-e[neg]) / 13.0) - 1.0
    s[~neg] = np.exp((e[~neg]) / 10.0) - 1.0
    return float(s.sum()), float(s.mean())


# ==========================================================
# 2) Patchify + Dataset
# ==========================================================
def patchify_window(X_window: torch.Tensor, patch_len: int, pad_value: float = -99.0):
    assert X_window.dim() == 2
    L, C = X_window.shape
    P = patch_len
    N = (L + P - 1) // P
    L_pad = N * P
    pad_len = L_pad - L

    if pad_len > 0:
        pad = X_window.new_full((pad_len, C), pad_value)
        Xp = torch.cat([X_window, pad], dim=0)  # (L_pad, C)
    else:
        Xp = X_window

    # (N, P, C) -> (N, C, P)
    Xp = Xp.view(N, P, C).transpose(1, 2).contiguous()

    # patch 内每个 timestep 是否全 padding
    timestep_is_pad = (Xp == pad_value).all(dim=1)
    # patch 是否全 padding
    pad_mask = timestep_is_pad.all(dim=1)

    return Xp, pad_mask


class NCMAPSSPatchDataset(Dataset):
    def __init__(
        self,
        X_seq: dict,
        y_seq: dict,
        units: list,
        L: int,
        P: int,
        S: int = 1,
        downsample: int = 10,
        pad_value: float = -99.0,
        shuffle_windows: bool = True,
        seed: int = 42,
    ):
        self.units = [int(u) for u in units]
        self.L = int(L)
        self.P = int(P)
        self.S = int(S)
        self.downsample = int(downsample)
        self.pad_value = float(pad_value)

        # ---- downsample cache ----
        self.X_ds, self.y_ds, self.T_ds = {}, {}, {}
        for u in self.units:
            self.X_ds[u] = X_seq[u][::self.downsample].astype(np.float32)
            self.y_ds[u] = y_seq[u][::self.downsample].astype(np.float32)
            self.T_ds[u] = len(self.y_ds[u])

        # ---- window index ----
        index = []
        for u in self.units:
            T = self.T_ds[u]
            for t in range(self.L - 1, T, self.S):
                start = t - self.L + 1
                end = t + 1
                index.append((u, start, end))
        self.index = np.array(index, dtype=np.int64)

        if shuffle_windows:
            rng = np.random.default_rng(seed)
            self.index = self.index[rng.permutation(len(self.index))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int):
        u, start, end = self.index[i]
        u = int(u)

        Xw = self.X_ds[u][start:end]  # (L, C)
        yw = float(self.y_ds[u][end - 1])  # scalar

        Xw_t = torch.as_tensor(Xw, dtype=torch.float32)
        Xp, pad_mask = patchify_window(Xw_t, patch_len=self.P, pad_value=self.pad_value)
        valid_mask = (~pad_mask).to(torch.long)  # (N,)

        return (
            Xp,  # (N,C,P)
            valid_mask,  # (N,)
            torch.tensor(yw, dtype=torch.float32),
            torch.tensor(u, dtype=torch.long),
            torch.tensor(end - 1, dtype=torch.long),
        )


# ==========================================================
# 3) RUL Head & Model Wrappers
# ==========================================================
class RULRegressionHead(nn.Module):
    """
    通用回归头：
    - 输入 (B, L, D): 先 masked mean pool -> (B, D) -> MLP -> (B,)
    - 输入 (B, D): 也支持（当作 L=1 的特征）-> MLP
    """
    def __init__(self, d_model, hidden_dim=None, dropout=0.1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = d_model * 2
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, padding_mask=None):
        if x.dim() == 2:
            x_pool = x
        else:
            # x: (B, L, D)
            if padding_mask is not None:
                mask = padding_mask.unsqueeze(-1).to(x.dtype)  # (B,L,1)
                x = x * mask
                sum_x = x.sum(dim=1)
                count = mask.sum(dim=1).clamp(min=1e-9)
                x_pool = sum_x / count
            else:
                x_pool = x.mean(dim=1)

        x_pool = self.dropout(x_pool)
        out = self.mlp(x_pool)
        return out.view(-1)


class BaselineBase(nn.Module):
    def _prepare_input(self, xb, padding_mask):
        """(B, N, C, P) -> (B, L, C)"""
        B, N, C, P = xb.shape
        if (xb == PAD_VALUE).any():
            xb = xb.clone()
            xb[xb == PAD_VALUE] = 0.0
        if padding_mask is not None:
            mask_expanded = padding_mask.reshape(B, N, 1, 1).to(xb.dtype)
            xb = xb * mask_expanded
        x = xb.permute(0, 1, 3, 2).reshape(B, N * P, C)
        return x


class TimesNetRULBaseline(BaselineBase):
    def __init__(self, args, input_dim: int, seq_len: int, patch_len: int):
        super().__init__()
        self.P = patch_len
        self.L = seq_len * patch_len
        self.C = input_dim

        cfg = _SNS(
            task_name="classification",
            seq_len=self.L,
            label_len=0,
            pred_len=0,
            enc_in=self.C,
            c_out=self.C,
            num_class=1,
            d_model=args.d_model,
            d_ff=args.d_ff,
            e_layers=args.e_layers,
            top_k=args.top_k,
            num_kernels=args.num_kernels,
            dropout=args.dropout,
            embed=args.embed,
            freq=args.freq,
        )
        self.backbone = TimesNet.Model(cfg).float()
        self.rul_head = RULRegressionHead(d_model=args.d_model, dropout=args.dropout)

    def forward(self, xb, padding_mask=None, raw_x=None):
        x = self._prepare_input(xb, padding_mask)  # (B, L, C)

        B = x.shape[0]
        if padding_mask is not None:
            mask_seq = padding_mask.unsqueeze(-1).repeat(1, 1, self.P).view(B, -1).to(x.dtype)
        else:
            mask_seq = None

        enc_out = self.backbone.enc_embedding(x, None)
        for i in range(len(self.backbone.model)):
            enc_out = self.backbone.layer_norm(self.backbone.model[i](enc_out))

        rul = self.rul_head(enc_out, padding_mask=mask_seq)  # enc_out: (B,L,d_model)
        return {"rul": rul}


class iTransformerRULBaseline(BaselineBase):
    """
    iTransformer:
      - enc_embedding: (B, L, C) -> (B, C, d_model)
      - encoder attends over variables (C tokens)
    我们做：mean over C -> (B, d_model) -> RUL MLP
    """
    def __init__(self, args, input_dim: int, seq_len: int, patch_len: int):
        super().__init__()
        self.P = patch_len
        self.L = seq_len * patch_len
        self.C = input_dim

        cfg = _SNS(
            task_name="classification",
            seq_len=self.L,
            label_len=0,
            pred_len=0,
            enc_in=self.C,
            c_out=self.C,
            num_class=1,
            d_model=args.d_model,
            n_heads=args.n_heads,
            e_layers=args.e_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            embed=args.embed,
            freq=args.freq,
            factor=3,
            activation="gelu",
            output_attention=False,
        )
        self.backbone = iTransformer.Model(cfg).float()

        self.rul_head = nn.Sequential(
            nn.Linear(args.d_model, args.d_model * 2),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.d_model * 2, 1),
        )

    def forward(self, xb, padding_mask=None, raw_x=None):
        x = self._prepare_input(xb, padding_mask)  # (B,L,C)

        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev

        enc_out = self.backbone.enc_embedding(x, None)  # (B,C,d_model)
        enc_out, _ = self.backbone.encoder(enc_out, None)

        feat = enc_out.mean(dim=1)                     # (B,d_model)
        rul = self.rul_head(feat).squeeze(-1)          # (B,)
        return {"rul": rul}


class PatchTSTRULBaseline(BaselineBase):
    def __init__(self, args, input_dim: int, seq_len: int, patch_len: int):
        super().__init__()
        self.P = patch_len
        self.L = seq_len * patch_len
        self.C = input_dim

        ts_args = _SNS(
            task_name="classification",
            seq_len=self.L,
            label_len=0,
            pred_len=0,
            enc_in=self.C,
            c_out=self.C,  # ✅建议补上（有些版本会用到）
            num_class=1,  # ✅关键：PatchTST classification head 会访问它
            d_model=args.d_model,
            n_heads=args.n_heads,
            e_layers=args.e_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            factor=3,
            embed=args.embed,
            freq=args.freq,
            activation="gelu",
            output_attention=False,
        )

        self.backbone = PatchTST.Model(ts_args, patch_len=self.P, stride=self.P).float()
        self.rul_head = RULRegressionHead(d_model=args.d_model, dropout=args.dropout)

    def forward(self, xb, padding_mask=None, raw_x=None):
        x = self._prepare_input(xb, padding_mask)  # (B,L,C)
        B, L, C = x.shape

        # PatchTST 常用的 RevIN-like normalization
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev

        x = x.permute(0, 2, 1)                       # (B,C,L)
        enc_out, n_vars = self.backbone.patch_embedding(x)  # (B*C, Np, d_model)
        enc_out, _ = self.backbone.encoder(enc_out)

        feat_per_var = enc_out.mean(dim=1)            # (B*C,d_model)
        feat_reshaped = feat_per_var.view(B, C, -1)   # (B,C,d_model)
        sys_feat = feat_reshaped.mean(dim=1)          # (B,d_model)

        rul = self.rul_head(sys_feat)                 # (B,)
        return {"rul": rul}


class BiLSTMRULBaseline(BaselineBase):
    def __init__(self, args, input_dim: int, seq_len: int, patch_len: int):
        super().__init__()
        self.P = patch_len
        self.L = seq_len * patch_len
        self.C = input_dim

        hidden_size = args.d_model // 2
        self.lstm = nn.LSTM(
            input_size=self.C,
            hidden_size=hidden_size,
            num_layers=args.e_layers,
            batch_first=True,
            bidirectional=True,
            dropout=args.dropout if args.e_layers > 1 else 0,
        )
        self.rul_head = RULRegressionHead(d_model=hidden_size * 2, dropout=args.dropout)

    def forward(self, xb, padding_mask=None, raw_x=None):
        x = self._prepare_input(xb, padding_mask)  # (B,L,C)
        self.lstm.flatten_parameters()
        enc_out, _ = self.lstm(x)                  # (B,L,2h)

        B = x.shape[0]
        if padding_mask is not None:
            mask_seq = padding_mask.unsqueeze(-1).repeat(1, 1, self.P).view(B, -1).to(x.dtype)
        else:
            mask_seq = None

        rul = self.rul_head(enc_out, padding_mask=mask_seq)
        return {"rul": rul}


class TimeMixerRULBaseline(BaselineBase):
    def __init__(self, args, input_dim: int, seq_len: int, patch_len: int):
        super().__init__()
        self.P = patch_len
        self.L = seq_len * patch_len
        self.C = input_dim

        cfg = _SNS(
            task_name="anomaly_detection",
            seq_len=self.L,
            label_len=0,
            pred_len=0,
            enc_in=self.C,
            c_out=self.C,
            d_model=args.d_model,
            d_ff=args.d_ff,
            e_layers=args.e_layers,
            dropout=args.dropout,
            embed=args.embed,
            freq=args.freq,
            down_sampling_layers=3,
            down_sampling_window=2,
            down_sampling_method="avg",
            channel_independence=1,
            decomp_method="moving_avg",
            moving_avg=25,
            use_norm=1,
        )
        self.backbone = TimeMixer.Model(cfg).float()
        self.rul_head = RULRegressionHead(d_model=self.C, dropout=args.dropout)

    def forward(self, xb, padding_mask=None, raw_x=None):
        x = self._prepare_input(xb, padding_mask)     # (B,L,C)
        dec_out = self.backbone(x, None, None, None)  # (B,L,C)

        B = x.shape[0]
        if padding_mask is not None:
            mask_seq = padding_mask.unsqueeze(-1).repeat(1, 1, self.P).view(B, -1).to(x.dtype)
        else:
            mask_seq = None

        rul = self.rul_head(dec_out, padding_mask=mask_seq)
        return {"rul": rul}


def build_rul_baseline(backbone: str, args, input_dim: int, seq_len: int, patch_len: int):
    b = backbone.lower()
    if b == "patchtst":
        return PatchTSTRULBaseline(args, input_dim=input_dim, seq_len=seq_len, patch_len=patch_len)
    if b == "timesnet":
        return TimesNetRULBaseline(args, input_dim=input_dim, seq_len=seq_len, patch_len=patch_len)
    if b == "itransformer":
        return iTransformerRULBaseline(args, input_dim=input_dim, seq_len=seq_len, patch_len=patch_len)
    if b == "bilstm":
        return BiLSTMRULBaseline(args, input_dim=input_dim, seq_len=seq_len, patch_len=patch_len)
    if b == "timemixer":
        return TimeMixerRULBaseline(args, input_dim=input_dim, seq_len=seq_len, patch_len=patch_len)
    raise ValueError(f"Unknown backbone: {backbone}")


# ==========================================================
# 4) Train / Eval
# ==========================================================
def train_one_epoch(model, loader, optimizer, device, epoch, reg_weight=0.0, max_norm=1.0):
    model.train()
    meters = {"loss": [], "mse": [], "reg": []}

    pbar = tqdm(loader, desc=f"Train Ep {epoch}")
    for xb, maskb, yb, ub, endb in pbar:
        xb = xb.to(device)
        maskb = maskb.to(device)
        yb = yb.to(device)

        out = model(xb, padding_mask=maskb, raw_x=xb)
        pred = out["rul"].view(-1)

        loss_mse = F.mse_loss(pred, yb)
        loss_reg = out.get("loss_reg", torch.tensor(0.0, device=device))
        final_loss = loss_mse + (reg_weight * loss_reg)

        optimizer.zero_grad(set_to_none=True)
        final_loss.backward()
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        meters["loss"].append(final_loss.item())
        meters["mse"].append(loss_mse.item())
        meters["reg"].append(loss_reg.item())

        pbar.set_postfix({"MSE": f"{loss_mse.item():.3f}"})

    return {k: float(np.mean(v)) if len(v) else 0.0 for k, v in meters.items()}


@torch.no_grad()
def eval_rul_rmse_nasa(model, loader, device, mode="val"):
    model.eval()
    all_pred, all_true, all_unit, all_end = [], [], [], []

    for xb, maskb, yb, ub, endb in tqdm(loader, desc=f"Eval {mode}"):
        xb = xb.to(device)
        maskb = maskb.to(device)
        yb = yb.to(device)

        out = model(xb, padding_mask=maskb, raw_x=xb)
        pred = out["rul"].view(-1)

        all_pred.append(pred.detach().cpu())
        all_true.append(yb.detach().cpu())
        all_unit.append(ub.detach().cpu())
        all_end.append(endb.detach().cpu())

    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()
    unit = torch.cat(all_unit).numpy().astype(int)
    endi = torch.cat(all_end).numpy().astype(int)

    err = pred - true
    rmse_all = float(np.sqrt(np.mean(err ** 2)))
    nasa_sum_all, nasa_mean_all = nasa_score(err)

    overall = {
        "rmse_all_windows": rmse_all,
        "nasa_sum_all_windows": nasa_sum_all,
        "nasa_mean_all_windows": nasa_mean_all,
    }

    # per-unit last window
    last_pred, last_true = [], []
    units_unique = np.unique(unit)
    for u in units_unique:
        m = (unit == u)
        if not np.any(m):
            continue
        j = np.argmax(endi[m])
        last_pred.append(pred[m][j])
        last_true.append(true[m][j])

    if len(last_pred) > 0:
        last_pred = np.array(last_pred, dtype=np.float64)
        last_true = np.array(last_true, dtype=np.float64)
        err_last = last_pred - last_true
        rmse_last = float(np.sqrt(np.mean(err_last ** 2)))
        nasa_sum_last, nasa_mean_last = nasa_score(err_last)
    else:
        rmse_last, nasa_sum_last, nasa_mean_last = 0.0, 0.0, 0.0

    per_unit_last = {
        "rmse_last_window": rmse_last,
        "nasa_sum_last_window": nasa_sum_last,
        "nasa_mean_last_window": nasa_mean_last,
        "n_units": int(len(units_unique)),
    }

    # stages
    stage_results = {}
    for stage_name, (min_rul, max_rul) in {
        "long": (80, np.inf),
        "medium": (30, 80),
        "short": (0, 30),
    }.items():
        mask = (true >= min_rul) & (true <= max_rul)
        if np.sum(mask) > 0:
            stage_err = pred[mask] - true[mask]
            stage_rmse = np.sqrt(np.mean(stage_err ** 2))
            stage_nasa_sum, _ = nasa_score(stage_err)
            stage_results[stage_name] = {
                "rmse": float(stage_rmse),
                "nasa_sum": float(stage_nasa_sum),
                "n_samples": int(np.sum(mask)),
            }
        else:
            stage_results[stage_name] = {"rmse": None, "nasa_sum": None, "n_samples": 0}

    return {"overall": overall, "per_unit_last": per_unit_last, "stages_all": stage_results}


# ==========================================================
# 5) Main
# ==========================================================
def main(args):
    set_seed(args.seed)
    device = torch.device(args.device)

    # ✅ 你的 unit-level split（以这个为准）
    train_units = [2, 5, 10, 16]
    val_units = [18, 20]
    test_units = [11, 14, 15]

    # ---- 1) Preprocess ----
    # ✅ 关键修复：train_units 必须传 train_units（不要用 preprocess 文件里的 TRAIN_UNITS 默认）
    df, feat_cols, X_final_seq, y_seq, cycle_seq, debiaser, xv_scaler = preprocess_pipeline(
        args.h5_path,
        train_units=train_units,
        K=args.kmeans_k,
        subsample=args.kmeans_subsample,
        batch_size=args.kmeans_batch_size,
        min_count=args.kmeans_min_count,
        eps=1e-6,
    )

    # 注：如果你想彻底避免 dev/test 混合导致的潜在泄漏，
    # 建议在 preprocess_cmapss.py 里 fit_* 的 df_tr 过滤加上 df["split"]=="dev"。

    # ---- 2) Dataset ----
    ds_tr = NCMAPSSPatchDataset(
        X_seq=X_final_seq, y_seq=y_seq, units=train_units,
        L=args.win_len, P=args.patch_len, S=args.win_stride,
        downsample=args.downsample, pad_value=PAD_VALUE,
        shuffle_windows=True, seed=args.seed
    )
    ds_va = NCMAPSSPatchDataset(
        X_seq=X_final_seq, y_seq=y_seq, units=val_units,
        L=args.win_len, P=args.patch_len, S=args.win_stride,
        downsample=args.downsample, pad_value=PAD_VALUE,
        shuffle_windows=False, seed=args.seed
    )
    ds_te = NCMAPSSPatchDataset(
        X_seq=X_final_seq, y_seq=y_seq, units=test_units,
        L=args.win_len, P=args.patch_len, S=args.win_stride,
        downsample=args.downsample, pad_value=PAD_VALUE,
        shuffle_windows=False, seed=args.seed
    )

    loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True, drop_last=True)
    loader_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True)
    loader_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True)

    # ---- 3) Build Model ----
    xb0, _, _, _, _ = ds_tr[0]  # (N,C,P)
    N = int(xb0.shape[0])
    C = int(xb0.shape[1])
    P = int(xb0.shape[2])

    args.seq_len = N
    args.input_dim = C
    args.patch_len = P

    print(f"[Model Config] N(Patches)={N}, C(Vars)={C}, P(PatchLen)={P}, L(Seq)={N * P}")

    model = build_rul_baseline(
        args.backbone, args,
        input_dim=C, seq_len=N, patch_len=P
    ).to(device)

    print(f"Model Params: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ---- 4) Training Loop ----
    best_val_rmse = float("inf")
    best_test_rmse = float("inf")
    best_test_nasa = float("inf")
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        logs = train_one_epoch(model, loader_tr, optimizer, device, epoch,
                               reg_weight=args.reg_weight, max_norm=args.max_norm)

        val_res = eval_rul_rmse_nasa(model, loader_va, device, mode="val")
        test_res = eval_rul_rmse_nasa(model, loader_te, device, mode="test")

        v_rmse = val_res["overall"]["rmse_all_windows"]
        t_rmse = test_res["overall"]["rmse_all_windows"]
        v_nasa = val_res["overall"]["nasa_sum_all_windows"]
        t_nasa = test_res["overall"]["nasa_sum_all_windows"]

        print(f"[Ep {epoch}] MSE={logs['mse']:.4f} | "
              f"Val RMSE={v_rmse:.2f} NASA={v_nasa:.2f} | "
              f"Test RMSE={t_rmse:.2f} NASA={t_nasa:.2f}")

        if v_rmse < best_val_rmse - args.min_delta:
            best_val_rmse = v_rmse
            best_test_rmse = t_rmse
            best_test_nasa = t_nasa
            no_improve = 0

            os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
            print(f"  >>> Saved Best Model (Val RMSE {best_val_rmse:.2f})")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Final Best (by Val RMSE) -> Test RMSE: {best_test_rmse:.2f}, Test NASA Score: {best_test_nasa:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--h5_path", type=str, required=True)
    p.add_argument("--downsample", type=int, default=10)
    p.add_argument("--win_len", type=int, default=50)
    p.add_argument("--win_stride", type=int, default=10)
    p.add_argument("--patch_len", type=int, default=10)

    # Train
    p.add_argument("--backbone", type=str, default="patchtst",
                   choices=["patchtst", "timesnet", "itransformer", "bilstm", "timemixer"])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", type=str, default="checkpoints/ncmapss_rul_baseline.pt")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min_delta", type=float, default=0.01)
    p.add_argument("--reg_weight", type=float, default=0.0)
    p.add_argument("--max_norm", type=float, default=1.0)

    # Preprocess (KMeans)
    p.add_argument("--kmeans_k", type=int, default=20)
    p.add_argument("--kmeans_subsample", type=int, default=300_000)
    p.add_argument("--kmeans_batch_size", type=int, default=4096)
    p.add_argument("--kmeans_min_count", type=int, default=2000)

    # Model Hyperparams
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=3)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--num_kernels", type=int, default=6)
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--freq", type=str, default="h")

    # Placeholder
    p.add_argument("--seq_len", type=int, default=-1)
    p.add_argument("--input_dim", type=int, default=-1)

    args = p.parse_args()
    main(args)
