"""
train_battery_models.py
-----------------------
NASA BatteryAgingARC-FY08Q4 电池 SOH/RUL 建模脚本

依赖 preprocess4battery.py 的输出（Battery/processed/）。
如尚未运行预处理，脚本会自动触发。

支持的模型
----------
非时序基线（逐循环特征输入）：
  - linear      : 岭回归（Ridge Regression）
  - rf          : 随机森林（Random Forest）
  - xgb         : XGBoost
  - lgbm        : LightGBM

时序模型（滑动窗口序列输入）：
  - lstm        : LSTM（单向，2 层）
  - transformer : Transformer Encoder
  - patchtst    : PatchTST（channel-independent patch Transformer）

评估协议
--------
留一电池法（LOO-CV）：4 折，每折以一块电池为测试集。
指标：MAE / RMSE / R²（分别针对 SOH 和 RUL 两个任务）。

用法示例
--------
# 训练全部模型（LOO-CV）
python Battery/train_battery_models.py

# 只训练 XGBoost，只预测 SOH
python Battery/train_battery_models.py --models xgb --tasks soh

# 训练 LSTM，窗口大小 20，epoch 100
python Battery/train_battery_models.py --models lstm --window-size 20 --epochs 100

# 训练 PatchTST，只预测 RUL
python Battery/train_battery_models.py --models patchtst --tasks rul

# 跳过预处理（已有 processed/ 目录）
python Battery/train_battery_models.py --skip-preprocess

输出
----
Battery/results/
  ├── metrics_summary.csv       所有模型 × 折 × 任务的评估指标
  ├── predictions_{model}_{bid}.csv  各折预测值 vs 真实值
  ├── feature_importance_{model}.csv  特征重要性（树模型）
  └── models/                   保存的模型文件
      ├── {model}_{task}_{bid}.pkl    sklearn 模型
      └── {model}_{task}_{bid}.pt     PyTorch 模型
"""

import os
import sys
import warnings
import argparse
import subprocess
import pickle
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 路径常量
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
PROCESSED_DIR = SCRIPT_DIR / "processed"
RESULTS_DIR   = SCRIPT_DIR / "results"
MODELS_DIR    = RESULTS_DIR / "models"

BATTERY_IDS   = ["B0005", "B0006", "B0007", "B0018"]
RATED_CAPACITY = 2.0

FEATURE_COLS = [
    "discharge_time", "voltage_min", "voltage_mean", "voltage_std",
    "voltage_start", "voltage_end", "voltage_slope_early",
    "current_mean", "current_std",
    "temp_mean", "temp_max", "temp_rise",
    "charge_integral", "energy_integral",
    "Re", "Rct",
]

TASK_TARGET = {
    "soh": "SOH",
    "rul": "RUL",
}


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算 MAE / RMSE / R²。"""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
    return {
        "MAE":  float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2":   float(r2_score(yt, yp)),
    }


def get_feat_target(df: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray]:
    """从 DataFrame 取特征矩阵和目标列，自动过滤缺失行。"""
    target_col = TASK_TARGET[task]
    valid_feats = [c for c in FEATURE_COLS if c in df.columns]
    sub = df[valid_feats + [target_col]].dropna()
    return sub[valid_feats].values, sub[target_col].values


def load_processed_data():
    """加载 features_normalized.csv 和 sequences/ 目录。"""
    norm_path = PROCESSED_DIR / "features_normalized.csv"
    if not norm_path.exists():
        raise FileNotFoundError(
            f"找不到预处理输出：{norm_path}\n"
            "请先运行：python Battery/preprocess4battery.py"
        )
    df_norm = pd.read_csv(norm_path)

    # LOO 折数据
    folds = []
    for bid in BATTERY_IDS:
        fold_dir = PROCESSED_DIR / f"loo_fold_{bid}"
        if not fold_dir.exists():
            continue
        folds.append({
            "test_battery": bid,
            "train": pd.read_csv(fold_dir / "train.csv"),
            "test":  pd.read_csv(fold_dir / "test.csv"),
        })

    # 序列数据
    seq_dir = PROCESSED_DIR / "sequences"
    sequences = {}
    for bid in BATTERY_IDS:
        xp = seq_dir / f"X_{bid}.npy"
        yp = seq_dir / f"y_{bid}.npy"
        if xp.exists() and yp.exists():
            sequences[bid] = {
                "X": np.load(xp),
                "y": np.load(yp),  # columns: [SOH, RUL]
            }

    return df_norm, folds, sequences


# ─────────────────────────────────────────────────────────────────────────────
# 非时序基线模型
# ─────────────────────────────────────────────────────────────────────────────

def build_sklearn_model(model_name: str):
    """构建 sklearn 回归模型。"""
    if model_name == "linear":
        return Ridge(alpha=1.0)
    elif model_name == "rf":
        return RandomForestRegressor(
            n_estimators=200, max_depth=10,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
    elif model_name == "xgb":
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("请安装 xgboost：pip install xgboost")
        return XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbosity=0
        )
    elif model_name == "lgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            raise ImportError("请安装 lightgbm：pip install lightgbm")
        return LGBMRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbose=-1
        )
    else:
        raise ValueError(f"未知模型：{model_name}")


def run_sklearn_loo(folds: list, model_name: str, task: str,
                    verbose: bool = True) -> tuple[pd.DataFrame, list]:
    """对 sklearn 模型执行 LOO-CV，返回指标 DataFrame 和预测记录列表。"""
    metrics_rows = []
    pred_records = []

    for fold in folds:
        test_bid = fold["test_battery"]
        X_train, y_train = get_feat_target(fold["train"], task)
        X_test,  y_test  = get_feat_target(fold["test"],  task)

        if len(X_train) == 0 or len(X_test) == 0:
            continue

        model = build_sklearn_model(model_name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        m = compute_metrics(y_test, y_pred)
        metrics_rows.append({
            "model": model_name, "task": task,
            "test_battery": test_bid, **m
        })

        if verbose:
            print(f"    [{model_name.upper()} | {task.upper()} | test={test_bid}]  "
                  f"MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}")

        # 保存预测
        test_sub = fold["test"].copy()
        valid_feats = [c for c in FEATURE_COLS if c in test_sub.columns]
        test_sub_clean = test_sub[valid_feats + [TASK_TARGET[task]]].dropna()
        test_sub_clean = test_sub_clean.copy()
        test_sub_clean["y_pred"] = y_pred
        test_sub_clean["model"]  = model_name
        test_sub_clean["task"]   = task
        test_sub_clean["test_battery"] = test_bid
        pred_records.append(test_sub_clean)

        # 保存模型
        model_path = MODELS_DIR / f"{model_name}_{task}_{test_bid}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        # 特征重要性（树模型）
        if hasattr(model, "feature_importances_"):
            valid_feats = [c for c in FEATURE_COLS if c in fold["train"].columns]
            fi_df = pd.DataFrame({
                "feature": valid_feats,
                "importance": model.feature_importances_,
            }).sort_values("importance", ascending=False)
            fi_path = RESULTS_DIR / f"feature_importance_{model_name}_{task}_{test_bid}.csv"
            fi_df.to_csv(fi_path, index=False)

    return pd.DataFrame(metrics_rows), pred_records


# ─────────────────────────────────────────────────────────────────────────────
# 时序模型（PyTorch）
# ─────────────────────────────────────────────────────────────────────────────

def _check_torch():
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError("请安装 PyTorch：pip install torch")


class LSTMModel:
    """双层单向 LSTM 回归模型（PyTorch 封装）。"""

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2):
        torch = _check_torch()
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size, hidden_size, num_layers,
                    batch_first=True, dropout=dropout if num_layers > 1 else 0.0
                )
                self.fc = nn.Sequential(
                    nn.Linear(hidden_size, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                )

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :]).squeeze(-1)

        self.net = _Net()
        self._torch = torch
        self._nn = nn

    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = 100, batch_size: int = 32, lr: float = 1e-3,
            verbose: bool = False):
        torch = self._torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self.net.to(device)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True, drop_last=False
        )

        optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = self._nn.MSELoss()

        net.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item() * len(xb)
            scheduler.step()
            if verbose and (ep + 1) % 20 == 0:
                print(f"      epoch {ep+1}/{epochs}  loss={ep_loss/len(X_t):.5f}")

        self._device = device
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch = self._torch
        net = self.net.to(self._device)
        net.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32).to(self._device)
            return net(X_t).cpu().numpy()

    def save(self, path: str):
        self._torch.save(self.net.state_dict(), path)


class TransformerModel:
    """Transformer Encoder 回归模型（PyTorch 封装）。"""

    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1):
        torch = _check_torch()
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_proj = nn.Linear(input_size, d_model)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead,
                    dim_feedforward=d_model * 4, dropout=dropout,
                    batch_first=True
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
                self.fc = nn.Sequential(
                    nn.Linear(d_model, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                )

            def forward(self, x):
                x = self.input_proj(x)
                x = self.encoder(x)
                return self.fc(x[:, -1, :]).squeeze(-1)

        self.net = _Net()
        self._torch = torch
        self._nn = nn

    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = 100, batch_size: int = 32, lr: float = 5e-4,
            verbose: bool = False):
        torch = self._torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self.net.to(device)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True, drop_last=False
        )

        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = self._nn.MSELoss()

        net.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item() * len(xb)
            scheduler.step()
            if verbose and (ep + 1) % 20 == 0:
                print(f"      epoch {ep+1}/{epochs}  loss={ep_loss/len(X_t):.5f}")

        self._device = device
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch = self._torch
        net = self.net.to(self._device)
        net.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32).to(self._device)
            return net(X_t).cpu().numpy()

    def save(self, path: str):
        self._torch.save(self.net.state_dict(), path)


class PatchTSTModel:
    """
    PatchTST 回归模型（channel-independent patch Transformer，PyTorch 封装）。

    Architecture
    ------------
    Input  : (B, seq_len, n_features)  — same shape as LSTM / Transformer inputs
    Patchify: per-channel unfolding → (B*C, n_patches, patch_len)
               default: seq_len=30, patch_len=5, stride=5 → n_patches=6
    patch_embed : Linear(patch_len, d_model)
    pos_embed   : learnable (1, n_patches, d_model)
    Encoder     : TransformerEncoder(nhead=4, n_layers=3, norm_first=True, batch_first=True)
    Pool        : mean over patch dimension → (B*C, d_model) → reshape (B, C*d_model)
    Head        : Linear(C*d_model, 256) → GELU → Dropout → Linear(256, 1) → squeeze → (B,)
    """

    def __init__(
        self,
        input_size: int,
        seq_len:    int = 30,
        patch_len:  int = 5,
        stride:     int = 5,
        d_model:    int = 64,
        nhead:      int = 4,
        num_layers: int = 3,
        dropout:    float = 0.1,
    ):
        torch = _check_torch()
        import torch.nn as nn

        n_patches   = (seq_len - patch_len) // stride + 1
        n_features  = input_size

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.seq_len   = seq_len
                self.patch_len = patch_len
                self.stride    = stride
                self.n_patches = n_patches
                self.n_features = n_features

                # Patch embedding (shared across channels)
                self.patch_embed = nn.Linear(patch_len, d_model)

                # Learnable positional embedding
                self.pos_embed = nn.Parameter(
                    torch.zeros(1, n_patches, d_model)
                )
                nn.init.trunc_normal_(self.pos_embed, std=0.02)

                # Transformer encoder (norm_first = Pre-LN, more stable)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 4,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(
                    encoder_layer, num_layers=num_layers
                )

                # Regression head
                self.head = nn.Sequential(
                    nn.Linear(n_features * d_model, 256),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(256, 1),
                )

            def forward(self, x):
                # x: (B, T, C)
                B, T, C = x.shape

                # Channel-independent patchify: (B, T, C) → (B*C, n_patches, patch_len)
                # Transpose to (B, C, T) then unfold along time
                x_t = x.permute(0, 2, 1)                    # (B, C, T)
                x_t = x_t.reshape(B * C, T)                 # (B*C, T)
                x_p = x_t.unfold(dimension=1,
                                  size=self.patch_len,
                                  step=self.stride)          # (B*C, n_patches, patch_len)

                # Patch embedding + positional encoding
                x_emb = self.patch_embed(x_p)               # (B*C, n_patches, d_model)
                x_emb = x_emb + self.pos_embed              # broadcast pos_embed

                # Transformer encoding
                x_enc = self.encoder(x_emb)                 # (B*C, n_patches, d_model)

                # Mean pool over patch dimension
                x_pool = x_enc.mean(dim=1)                  # (B*C, d_model)

                # Reshape back to (B, C*d_model)
                x_flat = x_pool.reshape(B, C * d_model)

                # Regression head → scalar (B,)
                out = self.head(x_flat).squeeze(-1)
                return out

        self.net        = _Net()
        self._torch     = torch
        self._nn        = nn

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs:     int   = 100,
        batch_size: int   = 32,
        lr:         float = 5e-4,
        verbose:    bool  = False,
    ):
        torch = self._torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self.net.to(device)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True, drop_last=False
        )

        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = self._nn.MSELoss()

        net.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item() * len(xb)
            scheduler.step()
            if verbose and (ep + 1) % 20 == 0:
                print(f"      epoch {ep+1}/{epochs}  loss={ep_loss/len(X_t):.5f}")

        self._device = device
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch = self._torch
        net = self.net.to(self._device)
        net.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32).to(self._device)
            return net(X_t).cpu().numpy()

    def save(self, path: str):
        self._torch.save(self.net.state_dict(), path)


def run_seq_loo(sequences: dict, model_name: str, task: str,
                epochs: int = 100, verbose: bool = True) -> tuple[pd.DataFrame, list]:
    """
    对时序模型执行 LOO-CV（序列版），返回指标 DataFrame 和预测记录。
    task_idx: SOH=0, RUL=1（对应 y 的列索引）。
    """
    task_idx = {"soh": 0, "rul": 1}[task]
    metrics_rows = []
    pred_records = []

    for test_bid in BATTERY_IDS:
        # 合并训练序列
        train_X = np.concatenate([
            sequences[bid]["X"] for bid in BATTERY_IDS if bid != test_bid
        ], axis=0)
        train_y = np.concatenate([
            sequences[bid]["y"][:, task_idx] for bid in BATTERY_IDS if bid != test_bid
        ], axis=0)

        test_X = sequences[test_bid]["X"]
        test_y = sequences[test_bid]["y"][:, task_idx]

        # 过滤 NaN（RUL 在早期可能有 NaN）
        train_mask = ~np.isnan(train_y)
        test_mask  = ~np.isnan(test_y)
        train_X, train_y = train_X[train_mask], train_y[train_mask]
        test_X,  test_y  = test_X[test_mask],   test_y[test_mask]

        if len(train_X) == 0 or len(test_X) == 0:
            continue

        input_size = train_X.shape[2]

        if model_name == "lstm":
            model = LSTMModel(input_size=input_size)
        elif model_name == "transformer":
            model = TransformerModel(input_size=input_size)
        elif model_name == "patchtst":
            model = PatchTSTModel(input_size=input_size, seq_len=train_X.shape[1])
        else:
            raise ValueError(f"未知时序模型：{model_name}")

        if verbose:
            print(f"    [{model_name.upper()} | {task.upper()} | test={test_bid}]  "
                  f"训练={len(train_X)} 窗口  测试={len(test_X)} 窗口")

        model.fit(train_X, train_y, epochs=epochs, verbose=verbose)
        y_pred = model.predict(test_X)

        m = compute_metrics(test_y, y_pred)
        metrics_rows.append({
            "model": model_name, "task": task,
            "test_battery": test_bid, **m
        })

        if verbose:
            print(f"      MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}")

        # 预测记录
        pred_df = pd.DataFrame({
            TASK_TARGET[task]: test_y,
            "y_pred": y_pred,
            "model": model_name,
            "task": task,
            "test_battery": test_bid,
        })
        pred_records.append(pred_df)

        # 保存模型权重
        model_path = str(MODELS_DIR / f"{model_name}_{task}_{test_bid}.pt")
        model.save(model_path)

    return pd.DataFrame(metrics_rows), pred_records


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

SKLEARN_MODELS    = {"linear", "rf", "xgb", "lgbm"}
SEQUENCE_MODELS   = {"lstm", "transformer", "patchtst"}


def main(models: list[str], tasks: list[str],
         epochs: int = 100, window_size: int = 30,
         skip_preprocess: bool = False, verbose: bool = True):

    def log(msg=""):
        if verbose:
            print(msg)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Step 0: 确保预处理输出存在 ─────────────────────────────────────────
    norm_csv = PROCESSED_DIR / "features_normalized.csv"
    if not norm_csv.exists() and not skip_preprocess:
        log("预处理输出不存在，自动运行 preprocess4battery.py ...")
        preprocess_script = SCRIPT_DIR / "preprocess4battery.py"
        ret = subprocess.run(
            [sys.executable, str(preprocess_script),
             "--window-size", str(window_size)],
            capture_output=False
        )
        if ret.returncode != 0:
            raise RuntimeError("预处理脚本执行失败，请手动运行后重试。")
    elif norm_csv.exists() and not skip_preprocess:
        log(f"检测到已有预处理数据：{norm_csv}")

    # ── Step 1: 加载数据 ────────────────────────────────────────────────────
    log("\n" + "=" * 60)
    log("加载预处理数据")
    log("=" * 60)
    df_norm, folds, sequences = load_processed_data()
    log(f"特征数据: {df_norm.shape[0]} 条记录, 电池: {df_norm['battery'].unique().tolist()}")
    log(f"LOO 折数: {len(folds)}")
    log(f"序列数据: {[(k, v['X'].shape) for k, v in sequences.items()]}")

    # ── Step 2: 逐模型、逐任务训练 ─────────────────────────────────────────
    all_metrics = []
    all_preds   = []

    for model_name in models:
        for task in tasks:
            log(f"\n{'─'*60}")
            log(f"模型: {model_name.upper()}  任务: {task.upper()}")
            log(f"{'─'*60}")

            if model_name in SKLEARN_MODELS:
                if len(folds) == 0:
                    log("  LOO 折数据不存在，跳过。")
                    continue
                metrics_df, preds = run_sklearn_loo(
                    folds, model_name, task, verbose=verbose
                )
            elif model_name in SEQUENCE_MODELS:
                if len(sequences) == 0:
                    log("  序列数据不存在，跳过。")
                    continue
                metrics_df, preds = run_seq_loo(
                    sequences, model_name, task,
                    epochs=epochs, verbose=verbose
                )
            else:
                log(f"  未知模型 {model_name}，跳过。")
                continue

            all_metrics.append(metrics_df)
            all_preds.extend(preds)

            # 保存该模型预测值
            if preds:
                pred_df = pd.concat(preds, ignore_index=True)
                pred_path = RESULTS_DIR / f"predictions_{model_name}_{task}.csv"
                pred_df.to_csv(pred_path, index=False)

    # ── Step 3: 汇总指标 ────────────────────────────────────────────────────
    log("\n" + "=" * 60)
    log("评估结果汇总")
    log("=" * 60)

    if not all_metrics:
        log("没有任何模型完成训练，请检查数据和模型配置。")
        return

    metrics_all = pd.concat(all_metrics, ignore_index=True)

    # ── 逐折展示（与主模型 run_battery.py 格式一致，不显示 R²）─────────────
    for task in tasks:
        task_df = metrics_all[metrics_all["task"] == task]
        if task_df.empty:
            continue
        log(f"\n{'='*58}")
        log(f"  LOO-CV RESULTS — {task.upper()}  (单位: cycles)")
        log(f"{'='*58}")
        log(f"  {'Model':<12} {'Battery':<8} {'MAE':>8} {'RMSE':>8}")
        log(f"  {'-'*38}")

        for model_name in task_df["model"].unique():
            model_df = task_df[task_df["model"] == model_name].set_index("test_battery")
            for bid in BATTERY_IDS:
                if bid not in model_df.index:
                    continue
                row = model_df.loc[bid]
                log(f"  {model_name.upper():<12} {bid:<8} {row['MAE']:>8.3f} {row['RMSE']:>8.3f}")
            maes  = model_df["MAE"].values
            rmses = model_df["RMSE"].values
            log(f"  {'':<12} {'Mean':<8} {np.mean(maes):>8.3f} {np.mean(rmses):>8.3f}")
            log(f"  {'-'*38}")

        log(f"{'='*58}")

    # 保存原始逐折数据（含 R²，供后续分析）
    metrics_path = RESULTS_DIR / "metrics_summary.csv"
    metrics_all.to_csv(metrics_path, index=False)
    log(f"\n逐折指标已保存 → {metrics_path}")

    # ── Step 4: 最优模型推荐（按 LOO-CV 均值 RMSE）──────────────────────────
    log("\n[各任务最优模型（按 LOO-CV 均值 RMSE）]")
    for task in tasks:
        sub = metrics_all[metrics_all["task"] == task]
        if sub.empty:
            continue
        best      = sub.groupby("model")["RMSE"].mean().idxmin()
        best_rmse = sub.groupby("model")["RMSE"].mean().min()
        best_mae  = sub.groupby("model")["MAE"].mean().min()
        log(f"  {task.upper()}: {best.upper()}  RMSE={best_rmse:.3f}  MAE={best_mae:.3f}")

    log(f"\n模型文件已保存至: {MODELS_DIR.resolve()}")
    return metrics_all


# ─────────────────────────────────────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NASA 电池数据集 SOH/RUL 模型训练（LOO-CV）"
    )
    parser.add_argument(
        "--models", nargs="+",
        default=["linear", "rf", "xgb", "lgbm", "lstm", "transformer", "patchtst"],
        choices=["linear", "rf", "xgb", "lgbm", "lstm", "transformer", "patchtst"],
        help="要训练的模型列表（默认：全部）",
    )
    parser.add_argument(
        "--tasks", nargs="+",
        default=["rul"],
        choices=["soh", "rul"],
        help="预测任务（默认：rul）",
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="时序模型训练轮数（默认：100）",
    )
    parser.add_argument(
        "--window-size", type=int, default=30,
        help="滑动窗口大小，与预处理保持一致（默认：30）",
    )
    parser.add_argument(
        "--skip-preprocess", action="store_true",
        help="跳过预处理（已存在 processed/ 目录时使用）",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="静默模式",
    )
    args = parser.parse_args()

    main(
        models=args.models,
        tasks=args.tasks,
        epochs=args.epochs,
        window_size=args.window_size,
        skip_preprocess=args.skip_preprocess,
        verbose=not args.quiet,
    )
