# src/data/preprocess_ev.py
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------------- 常量定义 ----------------
PAD_LEN = 64
VID_COL, TIME_COL = "vehicle_id", "time_step"
TTE_COL, REPAIR_COL = "length_of_study_time_step", "in_study_repair"
SURVIVAL_T_CAP = 1e6
EPS_SMOOTH = 1e-8

# --------- PCA (直方图降维) ---------
HIST_PCA_DIM = 40
HIST_PCA_MEAN: np.ndarray | None = None
HIST_PCA_W: np.ndarray | None = None

# --------- Scaler (计数器归一化) ---------
COUNTER_SCALER = StandardScaler()
DIFF_SCALER = StandardScaler()

# 直方图分组
HIST_GROUPS = {
    "167": [f"167_{i}" for i in range(10)],
    "272": [f"272_{i}" for i in range(10)],
    "291": [f"291_{i}" for i in range(11)],
    "158": [f"158_{i}" for i in range(10)],
    "459": [f"459_{i}" for i in range(20)],
    "397": [f"397_{i}" for i in range(36)],
}
HIST_COLS = sum(HIST_GROUPS.values(), [])

# 数值计数器
COUNTER_COLS = ["171_0", "666_0", "427_0", "100_0", "309_0", "835_0", "370_0", "837_0"]
SPEC_COLS = [f"Spec_{i}" for i in range(8)]


def _normalize_hist_per_group(df: pd.DataFrame) -> pd.DataFrame:
    """对每个直方图组做行归一化"""
    df = df.copy()
    for cols in HIST_GROUPS.values():
        vals = df[cols].to_numpy(dtype=np.float32)
        vals[~np.isfinite(vals)] = 0.0
        vals = np.clip(vals, a_min=0.0, a_max=None)
        vals += EPS_SMOOTH
        s = vals.sum(1, keepdims=True)
        s[s == 0] = 1.0
        df[cols] = vals / s
    return df


def _ensure_numeric_specs(df_spec: pd.DataFrame) -> pd.DataFrame:
    df = df_spec.copy()
    for c in SPEC_COLS:
        if c not in df: df[c] = pd.NA
        s = df[c]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            df[c] = pd.Categorical(s.astype("string").str.strip().str.lower()).codes
    return df


def build_spec_vocab(train_spec: pd.DataFrame, spec_cols=SPEC_COLS) -> dict:
    vocab = {}
    for c in spec_cols:
        vals = train_spec.get(c, pd.Series([], dtype="string")).astype("string").str.strip().str.lower()
        cats = pd.Categorical(vals)
        vocab[c] = {cat: i + 1 for i, cat in enumerate(cats.categories)}
    return vocab

def _tail_crop_ragged(X_list, Y_list, cens_list, mask_list, max_win):
    if max_win <= 0: return X_list, Y_list, cens_list, mask_list
    Xn, Yn, Mn = [], [], []
    for X, Y, m in zip(X_list, Y_list, mask_list):
        T_real = int(m.sum())
        if T_real > max_win:
            s = T_real - max_win
            Xn.append(X[s:T_real]);
            Yn.append(Y[s:T_real]);
            Mn.append(m[s:T_real])
        else:
            Xn.append(X[:T_real]);
            Yn.append(Y[:T_real]);
            Mn.append(m[:T_real])
    return Xn, Yn, cens_list, Mn



def apply_spec_vocab(df_spec: pd.DataFrame, vocab: dict, spec_cols=SPEC_COLS, vid_col=VID_COL) -> pd.DataFrame:
    df = df_spec.copy()
    for c in spec_cols:
        if c not in df: df[c] = pd.NA
        s = df[c].astype("string").str.strip().str.lower()
        df[c] = s.map(vocab.get(c, {})).fillna(0).astype(int)
    return df[[vid_col] + spec_cols]


def _fit_hist_pca(df_oper: pd.DataFrame, n_components: int = HIST_PCA_DIM) -> None:
    """在训练集上拟合 PCA"""
    global HIST_PCA_MEAN, HIST_PCA_W
    df_sorted = df_oper.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)
    df_sorted = _normalize_hist_per_group(df_sorted)
    hist_np = df_sorted[HIST_COLS].to_numpy(dtype=np.float32)
    mean = hist_np.mean(axis=0, keepdims=True)
    Hc = hist_np - mean
    U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    HIST_PCA_MEAN = mean
    HIST_PCA_W = Vt[:k].T.astype(np.float32, copy=False)
    print(f"[PCA] Fitted on {len(df_oper)} rows. Dim: {k}")


def _fit_counter_scalers(df_oper: pd.DataFrame) -> None:
    """在训练集上拟合 Scaler"""
    global COUNTER_SCALER, DIFF_SCALER
    counters = df_oper[COUNTER_COLS].fillna(0).to_numpy(dtype=np.float32)
    counters_log = np.log1p(counters)
    COUNTER_SCALER.fit(counters_log)

    df_sorted = df_oper.sort_values([VID_COL, TIME_COL])
    diffs = df_sorted.groupby(VID_COL)[COUNTER_COLS].diff().fillna(0).to_numpy(dtype=np.float32)
    DIFF_SCALER.fit(diffs)
    print(f"[Scaler] Fitted on {len(df_oper)} rows.")


def _build_feat_all(df_oper: pd.DataFrame, df_spec_enc: pd.DataFrame, is_train: bool = False) -> tuple[
    pd.DataFrame, np.ndarray]:
    df_oper_sorted = df_oper.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

    # 1. Hist PCA
    df_oper_sorted = _normalize_hist_per_group(df_oper_sorted)
    hist_np = df_oper_sorted[HIST_COLS].to_numpy(dtype=np.float32)
    hist_missing = df_oper_sorted[HIST_COLS].isna().to_numpy(dtype=np.float32)

    global HIST_PCA_MEAN, HIST_PCA_W
    if HIST_PCA_W is not None and HIST_PCA_MEAN is not None:
        H_used = (hist_np - HIST_PCA_MEAN) @ HIST_PCA_W
    else:
        H_used = hist_np  # Fallback (should not happen if fitted)

    # 2. Counters
    counters_raw = df_oper_sorted[COUNTER_COLS].fillna(0).to_numpy(dtype=np.float32)
    vids = df_oper_sorted[VID_COL].to_numpy()
    c_diff = np.zeros_like(counters_raw)
    c_diff[1:] = counters_raw[1:] - counters_raw[:-1]
    mask_new_car = np.concatenate(([True], vids[1:] != vids[:-1]))
    c_diff[mask_new_car] = 0.0

    counters_scaled = COUNTER_SCALER.transform(np.log1p(counters_raw))
    diffs_scaled = DIFF_SCALER.transform(c_diff)

    # 3. Specs
    time_np = df_oper_sorted[[TIME_COL]].to_numpy(dtype=np.float32)
    df_op_spec = df_oper_sorted[[VID_COL]].merge(df_spec_enc, on=VID_COL, how="left")
    specs_np = df_op_spec[SPEC_COLS].fillna(0).to_numpy(dtype=np.float32)

    # Concat: Time, Hist, Spec, Count, Diff, Mask
    feat_list = [time_np, H_used, specs_np, counters_scaled, diffs_scaled, hist_missing]
    feat_all = np.concatenate(feat_list, axis=1).astype(np.float32)

    return df_oper_sorted, feat_all


def _build_windows_for_vehicle(seq_full, end_indices, win, norm_time):
    T, C = seq_full.shape
    num_windows = len(end_indices)
    X_vehicle = np.zeros((num_windows, C, win), dtype=np.float32)

    for idx_i, i in enumerate(end_indices):
        s = max(0, int(i) - win + 1)
        e = int(i) + 1
        window_seq = seq_full[s:e, :]
        if e - s < win:
            pad = np.zeros((win - (e - s), C), dtype=np.float32)
            window_seq = np.concatenate([pad, window_seq], axis=0)

        if norm_time:
            t = window_seq[:, 0]
            scale = max(float(t.max() - t.min()), 1e-6)
            window_seq[:, 0] = (t - float(t.min())) / scale

        X_vehicle[idx_i] = window_seq.T
    return X_vehicle


def preprocess_dataset(
        df_oper: pd.DataFrame, df_tte: pd.DataFrame, df_spec: pd.DataFrame,
        win: int = PAD_LEN, stride: int = 0, max_windows_per_vehicle: int = 209,
        norm_time: bool = True, is_train: bool = False
):
    # === 关键修复：如果是训练集，先在内部拟合 Scaler ===
    if is_train:
        _fit_counter_scalers(df_oper)
        # PCA 应该在外部显式调用 _fit_hist_pca，这里只负责 Scaler

    df_oper, feat_all = _build_feat_all(df_oper.copy(), df_spec, is_train=is_train)

    X_per, y_per, t_per, vids, e_event = [], [], [], [], []
    df_tte = df_tte[[VID_COL, TTE_COL, REPAIR_COL]].copy()

    for vid, g in df_oper.groupby(VID_COL, sort=False):
        rows = g.index.to_numpy()
        times = g[TIME_COL].to_numpy(dtype=np.float32)
        T = len(rows)

        tte_row = df_tte[df_tte[VID_COL] == vid]
        if tte_row.empty: continue

        end_time = float(tte_row.iloc[0][TTE_COL])
        has_rep = int(tte_row.iloc[0][REPAIR_COL]) == 1
        deltas = np.clip(end_time - times, 0.0, SURVIVAL_T_CAP).astype(np.float32)

        # --- Patch 模式：按 patch_len=win 切片，而不是滑窗中心 ---
        # 约定：
        #   - 每个 patch 覆盖一个长度为 win 的连续时间片；
        #   - patch 的“结束位置”索引存放在 idx_all；
        #   - stride 表示 patch 之间在原始时间步上的间隔（patch_stride），
        #     默认用 win 做步长时为「不重叠 patch」。

        # patch 之间的步长：若 stride<=0，则退化为不重叠 patch（步长=win）
        patch_stride = stride if stride and stride > 0 else win

        # 从第一个完整 patch 的结尾开始（索引 win-1），每隔 patch_stride 取一个结尾索引
        if T >= win:
            idx_all = np.arange(win - 1, T, patch_stride, dtype=np.int64)
        else:
            # 序列比一个 patch 还短：只用最后一个时间步，内部会自动左侧 padding
            idx_all = np.array([T - 1], dtype=np.int64)

        # 控制每辆车最多的 patch 数量（从尾部保留 max_windows_per_vehicle 个）
        if max_windows_per_vehicle > 0 and len(idx_all) > max_windows_per_vehicle:
            idx_all = idx_all[-max_windows_per_vehicle:]

        X_vec = _build_windows_for_vehicle(feat_all[rows], idx_all, win=win, norm_time=norm_time)

        # Target for Regression: RUL (delta)
        y_vec = deltas[idx_all]  # This is the 'target'

        X_per.append(X_vec);
        y_per.append(y_vec);
        vids.append(int(vid))
        e_event.append(1 if has_rep else 0)

    if not X_per: return [], [], [], [], [], []

    # Standardizing output structure: X, Y(RUL), vid, TTE(unused), Event, Mask
    # Create dummy masks
    masks = [np.ones_like(y, dtype=np.int64) for y in y_per]

    return X_per, y_per, vids, [], e_event, masks