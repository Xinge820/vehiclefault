"""
preprocess4battery.py
---------------------
NASA BatteryAgingARC-FY08Q4 数据集预处理脚本

基于 dataset_analysis.ipynb 的分析结果，完成以下步骤：
  1. 加载 .mat 文件（B0005/B0006/B0007/B0018）
  2. 提取放电循环特征（14 维）
  3. 提取阻抗参数（Re/Rct），按比例插值对齐到放电循环轴
  4. 计算 SOH 和 RUL 标签
  5. Z-score 归一化（按电池内计算，消除个体差异）
  6. 生成滑动窗口序列（用于 LSTM/Transformer 时序建模）
  7. 留一电池法（LOO-CV）划分，输出 4 折训练/测试集
  8. 保存处理结果（CSV + NPZ）

输出目录：Battery/processed/
  ├── features_raw.csv         所有电池原始特征（含 Re/Rct/SOH/RUL）
  ├── features_normalized.csv  Z-score 归一化后特征
  ├── scaler_params.csv        每列的均值/标准差（供推理时反归一化）
  ├── loo_fold_{bid}/          留一法各折
  │   ├── train.csv
  │   └── test.csv
  └── sequences/               滑动窗口序列（NPZ）
      ├── X_{bid}.npy          (n_windows, window_size, n_features)
      └── y_{bid}.npy          (n_windows, 2)  [SOH, RUL]
"""

import os
import datetime
import warnings
import argparse

import numpy as np
import pandas as pd
import scipy.io

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 全局常量
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset", "BatteryAgingARC-FY08Q4")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "processed")

BATTERY_IDS = ["B0005", "B0006", "B0007", "B0018"]
RATED_CAPACITY = 2.0       # Ahr
EOL_THRESHOLD = 1.4        # Ahr（SOH = 70%）

DISCHARGE_CUTOFF = {       # 各电池放电截止电压 (V)
    "B0005": 2.7,
    "B0006": 2.5,
    "B0007": 2.2,
    "B0018": 2.5,
}

# 特征列（不含阻抗，阻抗单独处理后合并）
FEATURE_COLS = [
    "discharge_time",
    "voltage_min",
    "voltage_mean",
    "voltage_std",
    "voltage_start",
    "voltage_end",
    "voltage_slope_early",
    "current_mean",
    "current_std",
    "temp_mean",
    "temp_max",
    "temp_rise",
    "charge_integral",
    "energy_integral",
]

# 纳入归一化的完整特征列（含阻抗）
ALL_FEATURE_COLS = FEATURE_COLS + ["Re", "Rct"]

TARGET_COLS = ["capacity", "SOH", "RUL"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. 数据加载
# ─────────────────────────────────────────────────────────────────────────────

def matlab_datevec_to_datetime(dvec):
    """MATLAB date vector -> Python datetime（失败返回 None）。"""
    try:
        dvec = np.asarray(dvec).flatten()
        if len(dvec) < 6:
            return None
        sec = int(min(dvec[5], 59))
        return datetime.datetime(
            int(dvec[0]), int(dvec[1]), int(dvec[2]),
            int(dvec[3]), int(dvec[4]), sec,
        )
    except Exception:
        return None


def load_battery(battery_id: str) -> list[dict]:
    """
    加载单块电池 .mat 文件，返回解析后的循环列表。
    每条记录: {'type', 'ambient_temp', 'start_time', 'data'}
    """
    path = os.path.join(DATA_DIR, f"{battery_id}.mat")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到文件：{path}")

    mat = scipy.io.loadmat(path, simplify_cells=True)
    raw_cycles = mat[battery_id]["cycle"]

    parsed = []
    for cyc in raw_cycles:
        parsed.append({
            "type":         str(cyc.get("type", "")).strip(),
            "ambient_temp": float(np.squeeze(cyc.get("ambient_temperature", 24.0))),
            "start_time":   matlab_datevec_to_datetime(cyc.get("time", [])),
            "data":         cyc.get("data", {}),
        })
    return parsed


# ─────────────────────────────────────────────────────────────────────────────
# 2. 放电特征提取
# ─────────────────────────────────────────────────────────────────────────────

def extract_cycle_features(cycles: list[dict]) -> pd.DataFrame:
    """
    对每条放电循环提取 14 维统计特征 + 容量/SOH 标签。

    特征说明
    --------
    discharge_time      放电持续时长 (s)，容量最强代理（|r| ≈ 0.97~0.99）
    voltage_min/mean/std/start/end  端子电压统计量
    voltage_slope_early 前 10% 时段电压平均斜率（V/s），反映初期极化
    current_mean/std    |放电电流| 统计（近恒流 2A，std 反映 CC→截止阶段）
    temp_mean/max/rise  温度统计（rise = T_max - T_start）
    charge_integral     ∫|I|dt / 3600，电量积分 (Ahr)
    energy_integral     ∫|V·I|dt / 3600，能量积分 (Wh)
    """
    rows = []
    d_idx = 0

    for cyc in cycles:
        if cyc["type"] != "discharge":
            continue

        data = cyc["data"]
        t  = np.asarray(data.get("Time", [])).flatten()
        vm = np.asarray(data.get("Voltage_measured", [])).flatten()
        im = np.asarray(data.get("Current_measured", [])).flatten()
        tm = np.asarray(data.get("Temperature_measured", [])).flatten()

        n = min(len(t), len(vm), len(im), len(tm))
        if n < 10:
            d_idx += 1
            continue

        t, vm, im, tm = t[:n], vm[:n], im[:n], tm[:n]

        # 容量（NASA 数据集已直接提供积分结果）
        cap_raw = data.get("Capacity", None)
        if cap_raw is not None:
            arr = np.asarray(cap_raw).flatten()
            cap_val = float(arr[-1]) if len(arr) > 0 else np.nan
        else:
            cap_val = np.nan

        # 早期电压斜率（前 10% 时段）
        early_n = max(2, n // 10)
        dt_early = t[early_n - 1] - t[0]
        v_slope_early = (vm[early_n - 1] - vm[0]) / dt_early if dt_early > 0 else np.nan

        rows.append({
            "discharge_cycle":     d_idx,
            "discharge_time":      float(t[-1] - t[0]),
            "voltage_min":         float(vm.min()),
            "voltage_mean":        float(vm.mean()),
            "voltage_std":         float(vm.std()),
            "voltage_start":       float(vm[0]),
            "voltage_end":         float(vm[-1]),
            "voltage_slope_early": float(v_slope_early),
            "current_mean":        float(np.abs(im).mean()),
            "current_std":         float(np.abs(im).std()),
            "temp_mean":           float(tm.mean()),
            "temp_max":            float(tm.max()),
            "temp_rise":           float(tm.max() - tm[0]),
            "temp_start":          float(tm[0]),
            "charge_integral":     float(np.abs(np.trapz(im, t)) / 3600),
            "energy_integral":     float(np.abs(np.trapz(vm * im, t)) / 3600),
            "capacity":            cap_val,
            "SOH":                 cap_val / RATED_CAPACITY * 100 if not np.isnan(cap_val) else np.nan,
            "ambient_temp":        cyc["ambient_temp"],
        })
        d_idx += 1

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 3. 阻抗参数提取与对齐
# ─────────────────────────────────────────────────────────────────────────────

def extract_impedance_params(cycles: list[dict]) -> pd.DataFrame:
    """提取 EIS 阻抗循环中的 Re（电解质电阻）和 Rct（电荷转移电阻）。"""
    rows = []
    imp_idx = 0

    for cyc in cycles:
        if cyc["type"] != "impedance":
            continue
        data = cyc["data"]

        def scalar(key):
            v = data.get(key, None)
            if v is None:
                return np.nan
            arr = np.asarray(v).flatten()
            return float(arr[0]) if len(arr) > 0 else np.nan

        rows.append({
            "imp_cycle": imp_idx,
            "Re":        scalar("Re"),
            "Rct":       scalar("Rct"),
        })
        imp_idx += 1

    return pd.DataFrame(rows)


def align_impedance_to_discharge(cap_df: pd.DataFrame, imp_df: pd.DataFrame) -> pd.DataFrame:
    """
    将阻抗参数按比例插值对齐到放电循环时间轴。
    阻抗循环与放电循环数量不同步，采用归一化位置插值。
    """
    imp_valid = imp_df.dropna(subset=["Re", "Rct"]).reset_index(drop=True)
    if len(imp_valid) == 0:
        cap_df = cap_df.copy()
        cap_df["Re"] = np.nan
        cap_df["Rct"] = np.nan
        return cap_df

    n_cap = len(cap_df)
    n_imp = len(imp_valid)

    x_imp = np.linspace(0, 1, n_imp)
    x_cap = np.linspace(0, 1, n_cap)

    result = cap_df.copy()
    result["Re"]  = np.interp(x_cap, x_imp, imp_valid["Re"].values)
    result["Rct"] = np.interp(x_cap, x_imp, imp_valid["Rct"].values)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. RUL 计算
# ─────────────────────────────────────────────────────────────────────────────

def find_eol_cycle(df: pd.DataFrame, threshold: float = EOL_THRESHOLD):
    """首次容量低于 EOL 阈值的放电循环编号，未到达则返回 None。"""
    below = df[df["capacity"] < threshold]
    return int(below["discharge_cycle"].iloc[0]) if len(below) > 0 else None


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """计算每条记录的 RUL（剩余放电循环数），EOL 后置 0。"""
    eol = find_eol_cycle(df)
    df = df.copy()
    if eol is not None:
        df["RUL"] = (eol - df["discharge_cycle"]).clip(lower=0)
    else:
        # 未达到 EOL，以最大循环数作为参考上界
        df["RUL"] = (df["discharge_cycle"].max() - df["discharge_cycle"]).clip(lower=0)
    return df, eol


# ─────────────────────────────────────────────────────────────────────────────
# 5. Z-score 归一化
# ─────────────────────────────────────────────────────────────────────────────

def compute_scaler_params(df_all: pd.DataFrame) -> pd.DataFrame:
    """
    按电池内部计算 Z-score 参数（mean/std），消除个体容量差异。
    返回 scaler_params DataFrame，列为特征名，行为 [mean, std]。
    """
    params = {}
    for col in ALL_FEATURE_COLS:
        if col not in df_all.columns:
            continue
        params[col] = {
            "mean": df_all.groupby("battery")[col].transform("mean"),
            "std":  df_all.groupby("battery")[col].transform("std").replace(0, 1),
        }
    # 汇总各电池均值/std（整体水平，供推理用）
    records = []
    for col in ALL_FEATURE_COLS:
        if col not in df_all.columns:
            continue
        for bid in BATTERY_IDS:
            sub = df_all[df_all["battery"] == bid][col].dropna()
            if len(sub) == 0:
                continue
            records.append({
                "battery": bid,
                "feature": col,
                "mean":    float(sub.mean()),
                "std":     float(sub.std()) if sub.std() > 0 else 1.0,
            })
    return pd.DataFrame(records)


def normalize_features(df_all: pd.DataFrame) -> pd.DataFrame:
    """对 ALL_FEATURE_COLS 按电池内 Z-score 归一化，返回新 DataFrame。"""
    df_norm = df_all.copy()
    for col in ALL_FEATURE_COLS:
        if col not in df_norm.columns:
            continue
        group_mean = df_norm.groupby("battery")[col].transform("mean")
        group_std  = df_norm.groupby("battery")[col].transform("std").replace(0, 1)
        df_norm[col] = (df_norm[col] - group_mean) / group_std
    return df_norm


# ─────────────────────────────────────────────────────────────────────────────
# 6. 滑动窗口序列生成（用于时序模型）
# ─────────────────────────────────────────────────────────────────────────────

def make_sequences(df: pd.DataFrame, window_size: int = 30,
                   feature_cols: list = None, target_cols: list = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """
    对单块电池的特征 DataFrame 生成滑动窗口序列。

    Parameters
    ----------
    df           : 已归一化的单块电池 DataFrame，按 discharge_cycle 排序
    window_size  : 历史窗口大小（默认 30 次循环）
    feature_cols : 输入特征列名（默认 ALL_FEATURE_COLS）
    target_cols  : 预测目标列（默认 ['SOH', 'RUL']）

    Returns
    -------
    X : (n_windows, window_size, n_features)  float32
    y : (n_windows, n_targets)                float32
    """
    if feature_cols is None:
        feature_cols = ALL_FEATURE_COLS
    if target_cols is None:
        target_cols = ["SOH", "RUL"]

    df = df.dropna(subset=feature_cols + target_cols).sort_values("discharge_cycle")
    feat_arr = df[feature_cols].values.astype(np.float32)
    tgt_arr  = df[target_cols].values.astype(np.float32)

    n = len(feat_arr)
    if n < window_size:
        return np.empty((0, window_size, len(feature_cols)), dtype=np.float32), \
               np.empty((0, len(target_cols)), dtype=np.float32)

    X_list, y_list = [], []
    for i in range(window_size, n):
        X_list.append(feat_arr[i - window_size: i])
        y_list.append(tgt_arr[i])           # 预测窗口末端的 SOH/RUL

    return np.stack(X_list).astype(np.float32), np.stack(y_list).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 7. 留一电池法（LOO-CV）划分
# ─────────────────────────────────────────────────────────────────────────────

def loo_split(df_all: pd.DataFrame) -> list[dict]:
    """
    留一法：每次以一块电池作为测试集，其余三块作为训练集。
    返回 4 折列表，每折 {'test_battery', 'train', 'test'}。
    """
    folds = []
    for bid in BATTERY_IDS:
        folds.append({
            "test_battery": bid,
            "train": df_all[df_all["battery"] != bid].reset_index(drop=True),
            "test":  df_all[df_all["battery"] == bid].reset_index(drop=True),
        })
    return folds


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main(window_size: int = 30, verbose: bool = True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seq_dir = os.path.join(OUTPUT_DIR, "sequences")
    os.makedirs(seq_dir, exist_ok=True)

    def log(msg):
        if verbose:
            print(msg)

    # ── Step 1: 加载 & 特征提取 ──────────────────────────────────────────────
    log("=" * 60)
    log("Step 1: 加载 .mat 文件并提取特征")
    log("=" * 60)

    all_dfs = []
    eol_info = []

    for bid in BATTERY_IDS:
        log(f"  处理 {bid} ...")
        cycles = load_battery(bid)

        # 放电特征
        feat_df = extract_cycle_features(cycles)

        # 阻抗参数
        imp_df = extract_impedance_params(cycles)
        feat_df = align_impedance_to_discharge(feat_df, imp_df)

        # RUL 计算
        feat_df, eol = compute_rul(feat_df)
        feat_df["battery"] = bid

        n_dc = sum(1 for c in cycles if c["type"] == "discharge")
        n_ch = sum(1 for c in cycles if c["type"] == "charge")
        n_im = sum(1 for c in cycles if c["type"] == "impedance")
        cap_valid = feat_df["capacity"].dropna()

        log(f"    循环总数: {len(cycles)}  "
            f"(充电={n_ch}, 放电={n_dc}, 阻抗={n_im})")
        log(f"    有效放电记录: {len(feat_df)}")
        log(f"    容量: {cap_valid.iloc[0]:.4f} → {cap_valid.iloc[-1]:.4f} Ahr  "
            f"(SOH: {cap_valid.iloc[-1]/RATED_CAPACITY*100:.1f}%)")
        log(f"    EOL 循环: {eol if eol else '未达到'}")

        eol_info.append({
            "battery":     bid,
            "cutoff_V":    DISCHARGE_CUTOFF[bid],
            "n_discharge": n_dc,
            "eol_cycle":   eol if eol is not None else "N/A",
            "cap_init":    round(float(cap_valid.iloc[0]), 4),
            "cap_final":   round(float(cap_valid.iloc[-1]), 4),
            "soh_final":   round(cap_valid.iloc[-1] / RATED_CAPACITY * 100, 1),
        })

        all_dfs.append(feat_df)

    df_all = pd.concat(all_dfs, ignore_index=True)
    log(f"\n合并数据集: {df_all.shape[0]} 条记录, {df_all.shape[1]} 列")

    # ── Step 2: 保存原始特征 ─────────────────────────────────────────────────
    raw_path = os.path.join(OUTPUT_DIR, "features_raw.csv")
    df_all.to_csv(raw_path, index=False)
    log(f"\nStep 2: 原始特征已保存 → {raw_path}")

    # ── Step 3: Z-score 归一化 ──────────────────────────────────────────────
    log("\nStep 3: Z-score 归一化（按电池内部计算）")
    df_norm = normalize_features(df_all)

    norm_path = os.path.join(OUTPUT_DIR, "features_normalized.csv")
    df_norm.to_csv(norm_path, index=False)
    log(f"  归一化特征已保存 → {norm_path}")

    scaler_df = compute_scaler_params(df_all)
    scaler_path = os.path.join(OUTPUT_DIR, "scaler_params.csv")
    scaler_df.to_csv(scaler_path, index=False)
    log(f"  归一化参数已保存 → {scaler_path}")

    # ── Step 4: 留一法 LOO-CV 划分 ──────────────────────────────────────────
    log("\nStep 4: 留一电池法（LOO-CV）划分")
    folds = loo_split(df_norm)

    for fold in folds:
        test_bid = fold["test_battery"]
        fold_dir = os.path.join(OUTPUT_DIR, f"loo_fold_{test_bid}")
        os.makedirs(fold_dir, exist_ok=True)

        fold["train"].to_csv(os.path.join(fold_dir, "train.csv"), index=False)
        fold["test"].to_csv(os.path.join(fold_dir, "test.csv"),  index=False)

        log(f"  测试电池={test_bid}  "
            f"训练集={len(fold['train'])}条  测试集={len(fold['test'])}条  "
            f"→ {fold_dir}/")

    # ── Step 5: 滑动窗口序列 ────────────────────────────────────────────────
    log(f"\nStep 5: 生成滑动窗口序列（window_size={window_size}）")
    seq_summary = []

    for bid in BATTERY_IDS:
        sub = df_norm[df_norm["battery"] == bid].copy()
        X, y = make_sequences(sub, window_size=window_size)

        x_path = os.path.join(seq_dir, f"X_{bid}.npy")
        y_path = os.path.join(seq_dir, f"y_{bid}.npy")
        np.save(x_path, X)
        np.save(y_path, y)

        log(f"  {bid}: X={X.shape}  y={y.shape}  → {seq_dir}/")
        seq_summary.append({"battery": bid, "n_windows": X.shape[0],
                             "window_size": window_size,
                             "n_features": X.shape[2] if X.ndim == 3 else 0})

    # ── Step 6: 摘要输出 ─────────────────────────────────────────────────────
    log("\n" + "=" * 60)
    log("预处理完成 — 摘要")
    log("=" * 60)

    df_eol = pd.DataFrame(eol_info)
    log("\n[电池寿命信息]")
    log(df_eol.to_string(index=False))

    log("\n[特征统计（归一化后）]")
    stat_cols = [c for c in ALL_FEATURE_COLS if c in df_norm.columns]
    log(df_norm[stat_cols].describe().round(3).to_string())

    log("\n[滑动窗口序列]")
    log(pd.DataFrame(seq_summary).to_string(index=False))

    log(f"\n所有输出已写入: {os.path.abspath(OUTPUT_DIR)}")
    return df_all, df_norm, folds


# ─────────────────────────────────────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NASA BatteryAgingARC-FY08Q4 数据预处理"
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="数据集根目录（默认: ../dataset/BatteryAgingARC-FY08Q4）",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出目录（默认: Battery/processed/）",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="滑动窗口大小，单位：放电循环次数（默认: 30）",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="静默模式，不打印过程日志",
    )
    args = parser.parse_args()

    if args.data_dir:
        DATA_DIR = args.data_dir
    if args.output_dir:
        OUTPUT_DIR = args.output_dir

    main(window_size=args.window_size, verbose=not args.quiet)
