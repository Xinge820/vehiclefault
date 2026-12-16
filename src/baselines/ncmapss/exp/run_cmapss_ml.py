# run_ncmapss_ml_baselines.py
# ==========================================================
# 目的：
#   - 在 N-CMAPSS DS02 上跑纯机器学习 Baseline (XGBoost/RF/Ridge)
#   - 移除所有深度学习模型，仅保留数据处理管道
#   - 保持与 DL 版本完全一致的评估指标 (RMSE, NASA Score, Last-Window)
# ==========================================================

from __future__ import annotations

import argparse
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

# --- ML Libraries ---
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

# ====== N-CMAPSS 预处理 ======
# 请确保 data_provider 文件夹在 python path 下
from data_provider.preprocess_cmapss import preprocess_pipeline, TRAIN_UNITS, PAD_VALUE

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


def nasa_score(errors: np.ndarray):
    """
    errors: e = pred - true
    return: total_score, mean_score
    """
    e = errors
    s = np.empty_like(e, dtype=np.float64)
    neg = e < 0
    s[neg] = np.exp((-e[neg]) / 13.0) - 1.0
    s[~neg] = np.exp((e[~neg]) / 10.0) - 1.0
    return float(s.sum()), float(s.mean())


# ==========================================================
# 2) Dataset (保持不变，用于统一加载数据)
# ==========================================================
def patchify_window(X_window: torch.Tensor, patch_len: int, pad_value: float = -99.0):
    # ML Baseline 其实不需要 patch，但为了复用 Dataset 逻辑，保持不变
    # 后续会在 load_data_for_ml 里把它展平
    L, C = X_window.shape
    P = patch_len
    N = (L + P - 1) // P
    L_pad = N * P
    pad_len = L_pad - L

    if pad_len > 0:
        pad = X_window.new_full((pad_len, C), pad_value)
        Xp = torch.cat([X_window, pad], dim=0)
    else:
        Xp = X_window

    Xp = Xp.view(N, P, C).transpose(1, 2).contiguous()
    timestep_is_pad = (Xp == pad_value).all(dim=1)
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

        self.X_ds, self.y_ds, self.T_ds = {}, {}, {}
        for u in self.units:
            self.X_ds[u] = X_seq[u][::self.downsample].astype(np.float32)
            self.y_ds[u] = y_seq[u][::self.downsample].astype(np.float32)
            self.T_ds[u] = len(self.y_ds[u])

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
        Xw = self.X_ds[u][start:end]
        yw = float(self.y_ds[u][end - 1])
        Xw_t = torch.as_tensor(Xw, dtype=torch.float32)
        Xp, pad_mask = patchify_window(Xw_t, patch_len=self.P, pad_value=self.pad_value)
        valid_mask = (~pad_mask).to(torch.long)
        return (
            Xp, valid_mask,
            torch.tensor(yw, dtype=torch.float32),
            torch.tensor(u, dtype=torch.long),
            torch.tensor(end - 1, dtype=torch.long),
        )


# ==========================================================
# 3) ML Logic: Data Converter & Runner
# ==========================================================

def load_data_for_ml(loader, seq_len, input_dim, patch_len, verbose=True):
    """
    将 DataLoader 转换为 Numpy 矩阵，并保留 Unit 信息用于评估
    Return: X_all, y_all, u_all, end_all
    """
    X_list, y_list, u_list, end_list = [], [], [], []

    iterator = tqdm(loader, desc="Loading Data for ML") if verbose else loader

    for xb, maskb, yb, ub, endb in iterator:
        # xb: (B, N, C, P)
        B, N, C, P = xb.shape

        # 1. Handle Pad (Fill 0 for ML models)
        if (xb == PAD_VALUE).any():
            xb = xb.clone()
            xb[xb == PAD_VALUE] = 0.0

        # 2. Reshape & Flatten
        # (B, N, C, P) -> (B, N, P, C) -> (B, N*P, C) -> (B, N*P*C)
        # 将整个时间窗口的所有传感器值展平为一个长向量
        X_flat = xb.permute(0, 1, 3, 2).reshape(B, -1).numpy()

        X_list.append(X_flat)
        y_list.append(yb.numpy())
        u_list.append(ub.numpy())
        end_list.append(endb.numpy())

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(u_list, axis=0),
        np.concatenate(end_list, axis=0)
    )


class MLRunner:
    def __init__(self, model_name, args):
        self.model_name = model_name.lower()
        self.args = args

        if self.model_name == "xgboost":
            tree_method = "hist" if "cuda" in args.device else "auto"
            device = "cuda" if "cuda" in args.device else "cpu"
            print(f"Initializing XGBoost (device={device})...")
            self.model = xgb.XGBRegressor(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method=tree_method,
                device=device,
                random_state=args.seed,
                n_jobs=-1
            )

        elif self.model_name == "rf":
            print("Initializing Random Forest (CPU)...")
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=None,  # None 表示无限深，直到分完
                n_jobs=-1,
                random_state=args.seed,
                verbose=1
            )

        elif self.model_name == "ridge":
            print("Initializing Ridge Regression...")
            self.model = Ridge(alpha=1.0)

        else:
            raise ValueError(f"Unknown ML model: {model_name}")

    def fit(self, X_train, y_train, X_val, y_val):
        print(f"Training {self.model_name} with {X_train.shape[0]} samples...")
        if self.model_name == "xgboost":
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=50
            )
        else:
            self.model.fit(X_train, y_train)
        print("Training Finished.")

    def predict(self, X):
        return self.model.predict(X)


def eval_ml_detailed(runner, X, y, unit, endi, dataset_name="Test"):
    """
    模拟 DL 脚本中的 eval_rul_rmse_nasa，计算详细指标
    """
    print(f"\nEvaluating on {dataset_name} set...")
    pred = runner.predict(X)

    # RUL 物理约束：不应小于 0
    pred = np.maximum(pred, 0)

    # 1. Overall
    err = pred - y
    rmse_all = np.sqrt(np.mean(err ** 2))
    nasa_sum_all, nasa_mean_all = nasa_score(err)

    print(f"[{dataset_name}] Overall RMSE: {rmse_all:.2f} | NASA Sum: {nasa_sum_all:.0f}")

    # 2. Per-unit Last Window (最关键指标)
    last_pred, last_true = [], []
    units_unique = np.unique(unit)

    for u in units_unique:
        m = (unit == u)
        if not np.any(m): continue
        # 找到该 unit 时间最大的样本
        j = np.argmax(endi[m])
        last_pred.append(pred[m][j])
        last_true.append(y[m][j])

    if len(last_pred) > 0:
        last_pred = np.array(last_pred)
        last_true = np.array(last_true)
        err_last = last_pred - last_true
        rmse_last = np.sqrt(np.mean(err_last ** 2))
        nasa_sum_last, _ = nasa_score(err_last)

        print(f"[{dataset_name}] Last-Window RMSE: {rmse_last:.2f} | NASA Sum: {nasa_sum_last:.2f}")
    else:
        print(f"[{dataset_name}] Last-Window: No units found.")

    return rmse_all


# ==========================================================
# 4) Main
# ==========================================================
def main(args):
    set_seed(args.seed)

    # ---- 1. Preprocess (保持不变) ----
    df, feat_cols, X_final_seq, y_seq, cycle_seq, debiaser, xv_scaler = preprocess_pipeline(
        args.h5_path,
        train_units=TRAIN_UNITS,
        K=args.kmeans_k,
        subsample=args.kmeans_subsample,
        batch_size=args.kmeans_batch_size,
        min_count=args.kmeans_min_count,
        eps=1e-6,
    )

    train_units = [2, 5, 10, 16]
    val_units = [18, 20]
    test_units = [11, 14, 15]

    # ---- 2. Dataset & Loader ----
    ds_tr = NCMAPSSPatchDataset(
        X_seq=X_final_seq, y_seq=y_seq, units=train_units,
        L=args.win_len, P=args.patch_len, S=args.win_stride,
        downsample=args.downsample, pad_value=PAD_VALUE, shuffle_windows=True, seed=args.seed
    )
    ds_va = NCMAPSSPatchDataset(
        X_seq=X_final_seq, y_seq=y_seq, units=val_units,
        L=args.win_len, P=args.patch_len, S=args.win_stride,
        downsample=args.downsample, pad_value=PAD_VALUE, shuffle_windows=False, seed=args.seed
    )
    ds_te = NCMAPSSPatchDataset(
        X_seq=X_final_seq, y_seq=y_seq, units=test_units,
        L=args.win_len, P=args.patch_len, S=args.win_stride,
        downsample=args.downsample, pad_value=PAD_VALUE, shuffle_windows=False, seed=args.seed
    )

    loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    loader_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    loader_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # ---- 3. Load & Flatten Data for ML ----
    xb0, _, _, _, _ = ds_tr[0]
    N, C, P = xb0.shape[0], xb0.shape[1], xb0.shape[2]
    print(f"[Config] Flattening Data... N={N}, C={C}, P={P}. Feature Dim = {N * C * P}")

    X_train, y_train, u_train, end_train = load_data_for_ml(loader_tr, N, C, P, verbose=True)
    X_val, y_val, u_val, end_val = load_data_for_ml(loader_va, N, C, P, verbose=True)
    X_test, y_test, u_test, end_test = load_data_for_ml(loader_te, N, C, P, verbose=True)

    print(f"Train Shape: {X_train.shape}")
    print(f"Val Shape:   {X_val.shape}")
    print(f"Test Shape:  {X_test.shape}")

    # ---- 4. Train ML Model ----
    runner = MLRunner(args.backbone, args)
    runner.fit(X_train, y_train, X_val, y_val)

    # ---- 5. Evaluation ----
    eval_ml_detailed(runner, X_val, y_val, u_val, end_val, dataset_name="Validation")
    eval_ml_detailed(runner, X_test, y_test, u_test, end_test, dataset_name="Test")

    # Optional Save
    # import joblib
    # joblib.dump(runner.model, args.save_path.replace('.pt', '.pkl'))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--h5_path", type=str, required=True)
    p.add_argument("--downsample", type=int, default=10)
    p.add_argument("--win_len", type=int, default=100)
    p.add_argument("--win_stride", type=int, default=10)
    p.add_argument("--patch_len", type=int, default=10)

    # ML Model Selection
    p.add_argument("--backbone", type=str, default="xgboost",
                   choices=["xgboost", "rf", "ridge"])

    # Common Args
    p.add_argument("--batch_size", type=int, default=256)  # 加载数据时的批次，可以大一点
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", type=str, default="checkpoints/ml_baseline.pkl")

    # Preprocess
    p.add_argument("--kmeans_k", type=int, default=20)
    p.add_argument("--kmeans_subsample", type=int, default=300_000)
    p.add_argument("--kmeans_batch_size", type=int, default=4096)
    p.add_argument("--kmeans_min_count", type=int, default=2000)

    args = p.parse_args()
    main(args)