"""
底盘振动监测数据集 — 训练脚本
输出（供 demo 直接使用）：
  - dataset/chassis/chassis_vibration/vibration.csv   ← 平铺特征 + class 列
  - models/chassis_vibration/RandomForest.pkl
  - models/chassis_vibration/ExtraTrees.pkl
  - models/chassis_vibration/GradientBoosting.pkl
  - models/chassis_vibration/preprocess_meta.json

运行方式（在 E:/truck 或 E:/vehicle4demo/Chassis 目录均可）：
    python train.py
"""

import os
import json
import time
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib

# ===========================================================================
# 路径配置 — 输出到 demo 期望的目录
# ===========================================================================
# 脚本可从任意目录运行；DEMO_ROOT 为 E:/truck
_HERE = os.path.dirname(os.path.abspath(__file__))
# 向上最多两级寻找 app.py 所在的 demo 根目录
for _candidate in [_HERE, os.path.dirname(_HERE), os.path.join(os.path.dirname(_HERE), "..")]:
    if os.path.exists(os.path.join(_candidate, "app.py")):
        DEMO_ROOT = os.path.abspath(_candidate)
        break
else:
    DEMO_ROOT = _HERE  # fallback: 与脚本同目录

DATA_OUT_DIR  = os.path.join(DEMO_ROOT, "dataset", "chassis", "chassis_vibration")
MODEL_OUT_DIR = os.path.join(DEMO_ROOT, "models", "chassis_vibration")
os.makedirs(DATA_OUT_DIR, exist_ok=True)
os.makedirs(MODEL_OUT_DIR, exist_ok=True)

# ===========================================================================
# 类别定义
# ===========================================================================
CLASS_NAMES = ["正常", "左后悬架漏气", "轮毂轴承磨损", "制动卡滞"]
NUM_CLASSES  = len(CLASS_NAMES)   # 4
WINDOW_SIZE  = 64
STEP_SIZE    = 16


# ===========================================================================
# 1. 模拟数据生成（与 preprocess4chassis.py 保持一致）
# ===========================================================================
def generate_mock_data(time_steps: int = 2000) -> pd.DataFrame:
    np.random.seed(42)

    def make_scenario(label, base_p=6.0, base_t=60.0, base_v=0.1):
        df = pd.DataFrame({
            'v':          np.random.normal(80, 2, time_steps),
            'steer':      np.random.normal(0, 1, time_steps),
            'P_rl':       np.random.normal(base_p, 0.1, time_steps),
            'P_rr':       np.random.normal(base_p, 0.1, time_steps),
            'T_hub_l':    np.random.normal(base_t, 2, time_steps),
            'T_hub_r':    np.random.normal(base_t, 2, time_steps),
            'T_disc_l':   np.random.normal(base_t + 10, 5, time_steps),
            'T_disc_r':   np.random.normal(base_t + 10, 5, time_steps),
            'Vib_hub_l':  np.abs(np.random.normal(base_v, 0.05, time_steps)),
            'Vib_hub_r':  np.abs(np.random.normal(base_v, 0.05, time_steps)),
            'label': label,
        })
        return df

    df0 = make_scenario(0)
    df1 = make_scenario(1)
    df1['P_rl'] = (df1['P_rl']
                   - np.linspace(0, 1.5, time_steps)
                   + np.sin(np.linspace(0, 20 * np.pi, time_steps)) * 0.3)
    df2 = make_scenario(2)
    df2['Vib_hub_l'] += np.linspace(0, 0.8, time_steps)
    df2['T_hub_l']   += np.linspace(0, 20, time_steps)
    df3 = make_scenario(3)
    df3['T_disc_r']  += np.linspace(0, 60, time_steps)

    return pd.concat([df0, df1, df2, df3], ignore_index=True)


# ===========================================================================
# 2. 特征工程
# ===========================================================================
def engineer_features(df: pd.DataFrame):
    """添加物理差值特征 + 滑动平均去噪，返回 (X_scaled, y, feature_cols)"""
    df = df.copy()
    df['P_diff']     = df['P_rl']    - df['P_rr']
    df['T_hub_diff'] = df['T_hub_l'] - df['T_hub_r']
    df['T_disc_diff']= df['T_disc_l']- df['T_disc_r']
    df['Vib_diff']   = df['Vib_hub_l']- df['Vib_hub_r']

    smooth_cols = ['P_rl', 'P_rr', 'T_hub_l', 'T_hub_r', 'T_disc_l', 'T_disc_r']
    df[smooth_cols] = df[smooth_cols].rolling(window=10, min_periods=1).mean()

    feature_cols = [c for c in df.columns if c != 'label']
    X_raw = df[feature_cols].values.astype(np.float32)
    y     = df['label'].values.astype(np.int64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    return X_scaled, y, feature_cols


# ===========================================================================
# 3. 滑动窗口 → 统计特征提取
#    每个窗口 (window_size, n_channels) → 统计向量 (n_channels × n_stats,)
# ===========================================================================
_STATS = ["mean", "std", "max", "min", "skew", "kurt"]

def extract_window_features(X_win: np.ndarray, feature_cols: list) -> (np.ndarray, list):
    """
    X_win: (n_samples, window_size, n_channels)
    Returns: feat_matrix (n_samples, n_channels × 6), feat_names list
    """
    n_samples, win_len, n_ch = X_win.shape
    feat_list  = []
    feat_names = []

    for ci, col in enumerate(feature_cols):
        ch = X_win[:, :, ci]          # (n_samples, win_len)
        feat_list.append(ch.mean(axis=1))
        feat_list.append(ch.std(axis=1))
        feat_list.append(ch.max(axis=1))
        feat_list.append(ch.min(axis=1))
        feat_list.append(sp_stats.skew(ch, axis=1))
        feat_list.append(sp_stats.kurtosis(ch, axis=1))
        for stat in _STATS:
            feat_names.append(f"{col}__{stat}")

    feat_matrix = np.column_stack(feat_list).astype(np.float32)
    return feat_matrix, feat_names


def create_sliding_windows(X: np.ndarray, y: np.ndarray,
                            window_size: int = 64, step: int = 16):
    X_win, y_win = [], []
    for i in range(0, len(X) - window_size, step):
        X_win.append(X[i:i + window_size])
        y_win.append(y[i + window_size - 1])
    return np.array(X_win, dtype=np.float32), np.array(y_win, dtype=np.int64)


# ===========================================================================
# 4. 保存 vibration.csv（demo 读取格式）
# ===========================================================================
def save_vibration_csv(feat_matrix: np.ndarray, feat_names: list,
                        y: np.ndarray, out_path: str):
    df_out = pd.DataFrame(feat_matrix, columns=feat_names)
    df_out["class"] = y
    df_out.to_csv(out_path, index=False)
    print(f"[EXPORT] vibration.csv → {out_path}  ({len(df_out)} 行 × {len(feat_names)} 特征)")
    return df_out


# ===========================================================================
# 5. 训练 sklearn 分类模型并保存 .pkl
# ===========================================================================
MODELS_CFG = [
    ("RandomForest",      RandomForestClassifier(n_estimators=200, max_depth=None,
                                                  n_jobs=-1, random_state=42)),
    ("ExtraTrees",        ExtraTreesClassifier(n_estimators=200, max_depth=None,
                                                n_jobs=-1, random_state=42)),
    ("GradientBoosting",  GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                      learning_rate=0.1, random_state=42)),
]


def train_and_save(name, clf, X_train, y_train, X_test, y_test):
    print(f"\n[TRAIN] {name} ...")
    t0 = time.time()
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = clf.predict(X_test)
    acc     = accuracy_score(y_test, y_pred) * 100
    f1_mac  = f1_score(y_test, y_pred, average="macro",  zero_division=0) * 100
    print(f"[REPORT] {name} | Acc={acc:.2f}%  F1-macro={f1_mac:.2f}% | 耗时: {elapsed:.1f}s")

    pkl_path = os.path.join(MODEL_OUT_DIR, f"{name}.pkl")
    joblib.dump(clf, pkl_path)
    print(f"[EXPORT] {pkl_path}")
    return acc, f1_mac


# ===========================================================================
# 6. 保存 preprocess_meta.json
# ===========================================================================
def save_meta(feat_names: list, n_train: int, n_test: int,
              y_train: np.ndarray, y_test: np.ndarray):
    from collections import Counter
    dist = {str(k): int(v) for k, v in sorted(Counter(y_train.tolist()).items())}
    meta = {
        "features": feat_names,
        "target":   "class",
        "scaler":   "StandardScaler (on raw channels before windowing)",
        "window_size": WINDOW_SIZE,
        "window_step": STEP_SIZE,
        "window_stats": _STATS,
        "n_train": n_train,
        "n_test":  n_test,
        "class_names": CLASS_NAMES,
        "class_distribution_train": dist,
    }
    meta_path = os.path.join(MODEL_OUT_DIR, "preprocess_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[EXPORT] preprocess_meta.json → {meta_path}")


# ===========================================================================
# 7. 主流程
# ===========================================================================
if __name__ == "__main__":
    print("[SYSTEM] 底盘振动故障分类 — 训练 & 导出流水线启动")
    print(f"[SYSTEM] Demo 根目录: {DEMO_ROOT}")

    # 1. 生成 & 特征工程
    df_raw   = generate_mock_data(time_steps=2000)
    X_scaled, y_raw, feature_cols = engineer_features(df_raw)
    print(f"[INFO]  原始序列: {X_scaled.shape}  类别分布: {np.bincount(y_raw).tolist()}")

    # 2. 滑动窗口
    X_win, y_win = create_sliding_windows(X_scaled, y_raw,
                                           window_size=WINDOW_SIZE, step=STEP_SIZE)
    print(f"[INFO]  窗口数组: {X_win.shape}")

    # 3. 统计特征提取
    feat_matrix, feat_names = extract_window_features(X_win, feature_cols)
    print(f"[INFO]  统计特征维度: {feat_matrix.shape}")

    # 4. 训练/测试划分
    X_tr, X_te, y_tr, y_te = train_test_split(
        feat_matrix, y_win, test_size=0.2, random_state=42, stratify=y_win
    )
    print(f"[INFO]  Train: {X_tr.shape}  Test: {X_te.shape}")

    # 5. 保存 vibration.csv（全量，demo 加载后自行按 limit 截取）
    csv_path = os.path.join(DATA_OUT_DIR, "vibration.csv")
    save_vibration_csv(feat_matrix, feat_names, y_win, csv_path)

    # 6. 训练 & 保存 sklearn 模型
    summary = []
    for model_name, clf in MODELS_CFG:
        acc, f1_mac = train_and_save(model_name, clf, X_tr, y_tr, X_te, y_te)
        summary.append((model_name, acc, f1_mac))

    print(f"\n{'='*50}")
    print("  SUMMARY")
    print(f"{'='*50}")
    print(f"  {'Model':<22} {'Acc':>8} {'F1-macro':>10}")
    print(f"  {'-'*40}")
    for model_name, acc, f1_mac in summary:
        print(f"  {model_name:<22} {acc:>7.2f}%  {f1_mac:>8.2f}%")
    print(f"{'='*50}")

    # 7. 保存 preprocess_meta.json
    save_meta(feat_names, len(X_tr), len(X_te), y_tr, y_te)

    print("\n[SYSTEM] 全部完成。请重启 Flask demo 即可在底盘系统中选择此数据集。")