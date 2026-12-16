# preprocess_ncmaps_ds02_006.py
# N-CMAPSS DS02-006 preprocessing:
# 1) load h5 -> DataFrame
# 2) split to per-unit sequences
# 3) condition normalization for X_s via KMeans on W_norm (train-units only, no leakage)
# 4) global z-score for X_v (train-units only, no leakage)
# 5) build sliding windows (downsample to 0.1Hz by default)

import h5py
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans


# -----------------------------
# Global config (edit as needed)
# -----------------------------
SEED = 42
np.random.seed(SEED)

PAD_VALUE = -99.0

# Default columns in DS02-006
A_cols = ['unit', 'cycle', 'Fc', 'hs']
W_cols = ['alt', 'Mach', 'TRA', 'T2']
Xs_cols = ['T24', 'T30', 'T48', 'T50', 'P15', 'P2', 'P21', 'P24', 'Ps30', 'P40', 'P50', 'Nf', 'Nc', 'Wf']
Xv_cols = ['T40', 'P30', 'P45', 'W21', 'W22', 'W25', 'W31', 'W32', 'W48', 'W50', 'SmFan', 'SmLPC', 'SmHPC', 'phi']

# You keep only non-constant T cols (subset of T_dev's 10 dims)
T_cols = ['HPT_eff_mod', 'LPT_eff_mod', 'LPT_flow_mod']

T_cols_all = [
    'fan_eff_mod', 'fan_flow_mod', 'LPC_eff_mod', 'LPC_flow_mod', 'HPC_eff_mod', 'HPC_flow_mod',
    'HPT_eff_mod', 'HPT_flow_mod', 'LPT_eff_mod', 'LPT_flow_mod'
]

TRAIN_UNITS = [2, 5, 10, 16, 18, 20]


def build_df_from_split(f, split: str):
    A = f[f"A_{split}"][:]  # (N,4)
    W = f[f"W_{split}"][:]  # (N,4)
    Xs = f[f"X_s_{split}"][:]  # (N,14)
    Xv = f[f"X_v_{split}"][:]  # (N,14)
    Th = f[f"T_{split}"][:]  # (N,10) 绝大多数版本是 10 维；你之前写成(,3)可能是误注释
    Y = f[f"Y_{split}"][:].reshape(-1)  # (N,)

    df = pd.DataFrame(A, columns=A_cols)
    df[W_cols] = W
    df[Xs_cols] = Xs
    df[Xv_cols] = Xv
    idx_T = [T_cols_all.index(c) for c in T_cols]
    df[T_cols] = Th[:, idx_T]
    df["RUL"] = Y
    df["split"] = split
    return df
# -----------------------------
# 1) Load h5 -> DataFrame
# -----------------------------
def load_h5_to_df(h5_path: str,
                  A_cols=A_cols, W_cols=W_cols, Xs_cols=Xs_cols, Xv_cols=Xv_cols,
                  T_cols=T_cols, T_cols_all=T_cols_all) -> pd.DataFrame:

    with h5py.File(h5_path, "r") as f:
        df_dev = build_df_from_split(f, "dev")
        df_test = build_df_from_split(f, "test")
    df = pd.concat([df_dev, df_test], ignore_index=True) if df_test is not None else df_dev
    return df


# -----------------------------
# 2) Split flat df -> per-unit sequences
# -----------------------------
def split2seq(df: pd.DataFrame, feat_cols):
    """
    df -> dict of sequences:
      X_seq[u] : (Tu, D)
      y_seq[u] : (Tu,)
      cycle_seq[u] : (Tu,)
    """
    df2 = df.sort_values(["unit", "cycle"], kind="mergesort").reset_index(drop=True)

    X_seq = {}
    y_seq = {}
    cycle_seq = {}

    for u, g in df2.groupby("unit", sort=True):
        u = int(u)
        X_seq[u] = g[feat_cols].to_numpy(np.float32)
        y_seq[u] = g["RUL"].to_numpy(np.float32)
        cycle_seq[u] = g["cycle"].to_numpy(np.int32)

    return X_seq, y_seq, cycle_seq


# -----------------------------
# 3) Condition normalization (KMeans on W_norm, normalize X_s per cluster)
# -----------------------------
def fit_condition_normalizer(df, train_units,
                             W_cols, Xs_cols,
                             K=20, subsample=300_000,
                             batch_size=4096, random_state=42,
                             min_count=2000, eps=1e-6):
    """
    Fit on training units only (no leakage):
      - global mean/std for W
      - KMeans (MiniBatch) on W_norm
      - per-cluster mean/std for X_s (fallback to global if small cluster)
    """
    df_tr = df[df["unit"].isin(train_units)]

    W = df_tr[W_cols].to_numpy(np.float32)
    S = df_tr[Xs_cols].to_numpy(np.float32)

    mean_w = W.mean(axis=0)
    std_w = W.std(axis=0) + eps
    Wn = (W - mean_w) / std_w

    n = Wn.shape[0]
    if subsample is not None and n > subsample:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n, size=subsample, replace=False)
        Wn_fit = Wn[idx]
    else:
        Wn_fit = Wn

    kmeans = MiniBatchKMeans(
        n_clusters=K,
        batch_size=batch_size,
        random_state=random_state,
        n_init="auto"
    )
    kmeans.fit(Wn_fit)

    labels = kmeans.predict(Wn)

    mean_s_global = S.mean(axis=0)
    std_s_global = S.std(axis=0) + eps

    mu = np.zeros((K, S.shape[1]), dtype=np.float32)
    sd = np.zeros((K, S.shape[1]), dtype=np.float32)
    cnt = np.zeros(K, dtype=np.int64)

    for k in range(K):
        mask = (labels == k)
        cnt[k] = int(mask.sum())
        if cnt[k] >= min_count:
            Sk = S[mask]
            mu[k] = Sk.mean(axis=0)
            sd[k] = Sk.std(axis=0) + eps
        else:
            mu[k] = mean_s_global
            sd[k] = std_s_global

    return {
        "mean_w": mean_w.astype(np.float32),
        "std_w": std_w.astype(np.float32),
        "kmeans": kmeans,
        "mu_s": mu,
        "sd_s": sd,
        "K": K,
        "eps": eps,
        "cnt": cnt,
        "W_cols": list(W_cols),
        "Xs_cols": list(Xs_cols),
        "min_count": min_count,
    }


def apply_condition_normalizer_to_seq(X_seq, feat_cols, debiaser, W_cols, Xs_cols):
    """
    Apply to all units:
      - replace W with W_norm
      - replace X_s with per-cluster z-score
    """
    col2idx = {c: i for i, c in enumerate(feat_cols)}
    W_idx = [col2idx[c] for c in W_cols]
    Xs_idx = [col2idx[c] for c in Xs_cols]

    mean_w = debiaser["mean_w"]
    std_w = debiaser["std_w"]
    kmeans = debiaser["kmeans"]
    mu_s = debiaser["mu_s"]
    sd_s = debiaser["sd_s"]

    X_tilde = {}

    for u, X in X_seq.items():
        Xn = X.copy()

        W = Xn[:, W_idx]
        S = Xn[:, Xs_idx]

        W_norm = (W - mean_w[None, :]) / std_w[None, :]
        labels = kmeans.predict(W_norm)

        S_tilde = (S - mu_s[labels]) / sd_s[labels]

        Xn[:, W_idx] = W_norm.astype(np.float32)
        Xn[:, Xs_idx] = S_tilde.astype(np.float32)

        X_tilde[u] = Xn

    return X_tilde


# -----------------------------
# 4) Global z-score for X_v (train-only fit)
# -----------------------------
def fit_global_zscore(df, train_units, cols, eps=1e-6):
    df_tr = df[df["unit"].isin(train_units)]
    X = df_tr[cols].to_numpy(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + eps
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "cols": list(cols), "eps": eps}


def apply_global_zscore_to_seq(X_seq, feat_cols, scaler, target_cols):
    col2idx = {c: i for i, c in enumerate(feat_cols)}
    idx = [col2idx[c] for c in target_cols]

    mean = scaler["mean"]
    std = scaler["std"]

    X_out = {}
    for u, X in X_seq.items():
        Xn = X.copy()
        V = Xn[:, idx]
        Vn = (V - mean[None, :]) / std[None, :]
        Xn[:, idx] = Vn.astype(np.float32)
        X_out[u] = Xn

    return X_out


# -----------------------------
# 5) Sliding windows (unit-wise, then shuffle)
# -----------------------------
def build_window_index(cycle_seq, units, downsample=10, L=50, S=1):
    """
    Return index array (N,3): [unit, start, end_exclusive] in downsampled coordinates.
    Window is right-aligned at t:
      window = X_ds[t-L+1 : t+1]
    """
    rows = []
    for u in units:
        T = len(cycle_seq[u])
        T_ds = (T + downsample - 1) // downsample
        for t in range(L - 1, T_ds, S):
            start = t - L + 1
            end = t + 1
            rows.append((u, start, end))
    return np.array(rows, dtype=np.int64)


def shuffle_index(index, seed=42):
    rng = np.random.default_rng(seed)
    return index[rng.permutation(len(index))]


def fetch_windows_from_index(X_seq, y_seq, index, feat_dim, downsample=10):
    """
    Slice windows according to index from (possibly huge) per-unit sequences.
    Note: this function downsamples inside the loop (simple but slower).
    If you want faster, pre-downsample each unit once.
    """
    N = len(index)
    L = index[0, 2] - index[0, 1]
    D = feat_dim

    Xw = np.empty((N, L, D), dtype=np.float32)
    yw = np.empty((N,), dtype=np.float32)

    for i, (u, start, end) in enumerate(index):
        X_ds = X_seq[int(u)][::downsample]
        y_ds = y_seq[int(u)][::downsample]
        Xw[i] = X_ds[start:end]
        yw[i] = y_ds[end - 1]

    return Xw, yw


def downsample_seq(X_seq, y_seq, cycle_seq, downsample=10):
    """
    Pre-downsample each unit once (recommended for speed).
    """
    X_ds, y_ds, c_ds = {}, {}, {}
    for u in X_seq.keys():
        X_ds[u] = X_seq[u][::downsample].astype(np.float32)
        y_ds[u] = y_seq[u][::downsample].astype(np.float32)
        c_ds[u] = cycle_seq[u][::downsample].astype(np.int32)
    return X_ds, y_ds, c_ds


# -----------------------------
# Pipeline helper
# -----------------------------
def preprocess_pipeline(h5_path: str,
                        train_units=TRAIN_UNITS,
                        K=20,
                        subsample=300_000,
                        batch_size=4096,
                        min_count=2000,
                        eps=1e-6):
    """
    Full preprocessing:
      df -> X_seq -> condition norm (W + X_s) -> global zscore (X_v)
    Returns:
      df, feat_cols, X_final_seq, y_seq, cycle_seq, debiaser, xv_scaler
    """
    df = load_h5_to_df(h5_path)

    feat_cols = W_cols + Xs_cols + Xv_cols + T_cols
    X_seq, y_seq, cycle_seq = split2seq(df, feat_cols)

    debiaser = fit_condition_normalizer(
        df=df,
        train_units=train_units,
        W_cols=W_cols,
        Xs_cols=Xs_cols,
        K=K,
        subsample=subsample,
        batch_size=batch_size,
        random_state=SEED,
        min_count=min_count,
        eps=eps
    )
    X_tilde_seq = apply_condition_normalizer_to_seq(
        X_seq=X_seq,
        feat_cols=feat_cols,
        debiaser=debiaser,
        W_cols=W_cols,
        Xs_cols=Xs_cols
    )

    xv_scaler = fit_global_zscore(df, train_units, Xv_cols, eps=eps)
    X_final_seq = apply_global_zscore_to_seq(X_tilde_seq, feat_cols, xv_scaler, Xv_cols)

    return df, feat_cols, X_final_seq, y_seq, cycle_seq, debiaser, xv_scaler

