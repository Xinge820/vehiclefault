from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List
import torch
from torch.utils.data import Dataset
import random

# ---------------- 常量定义 ----------------
# Patch 参数
PATCH_LEN = 4
STRIDE = 2
MAX_NUM_PATCHES = 24

# Padding 必须是 -99.0，与模型端对齐
PAD_VALUE = -99.0

# 字段定义
VID_COL, TIME_COL = "vehicle_id", "time_step"
TTE_COL, REPAIR_COL = "length_of_study_time_step", "in_study_repair"
LABEL_COL = "class_label"

# 特征组
HIST_GROUPS = {
    "167": [f"167_{i}" for i in range(10)],
    "272": [f"272_{i}" for i in range(10)],
    "291": [f"291_{i}" for i in range(11)],
    "158": [f"158_{i}" for i in range(10)],
    "459": [f"459_{i}" for i in range(20)],
    "397": [f"397_{i}" for i in range(36)],
}
HIST_COLS = sum(HIST_GROUPS.values(), [])
# 计数器特征
COUNTER_COLS = ["171_0", "666_0", "427_0", "100_0", "309_0", "835_0", "370_0", "837_0"]
SPEC_COLS = [f"Spec_{i}" for i in range(8)]

# 计数器滑动窗口大小
COUNTER_WINDOW_SIZE = 20


def rul_to_class_scalar(rul: float) -> int:
    """
    Map RUL to discrete Scania classes:
      - class 0: (48, +inf)
      - class 1: (24, 48]
      - class 2: (12, 24]
      - class 3: (6, 12]
      - class 4: [0, 6]
    """
    r = max(float(rul), 0.0)
    if r > 48.0:
        return 0
    elif r > 24.0:
        return 1
    elif r > 12.0:
        return 2
    elif r > 6.0:
        return 3
    else:
        return 4


class ScaniaTransformerPreprocessor:
    def __init__(self,
                 patch_len: int = PATCH_LEN,
                 stride: int = STRIDE,
                 max_patches: int = MAX_NUM_PATCHES,
                 counter_window_size: int = COUNTER_WINDOW_SIZE):
        self.patch_len = patch_len
        self.stride = stride
        self.max_patches = max_patches
        self.total_input_len = (max_patches - 1) * stride + patch_len
        self.counter_window_size = counter_window_size

        self.diff_scaler = StandardScaler()
        self.spec_vocab = {}
        self.spec_num_classes = {}  # To store num classes for one-hot
        self.is_fitted = False

    def fit(self, df_oper_train: pd.DataFrame, df_spec_train: pd.DataFrame):
        print(f"[Fit] Transformer Preprocessor (Max History: {self.total_input_len} steps)")

        # 1. Diffs Scaler
        df_sorted = df_oper_train.sort_values([VID_COL, TIME_COL])
        diffs = df_sorted.groupby(VID_COL)[COUNTER_COLS].diff().fillna(0).to_numpy(dtype=np.float32)
        self.diff_scaler.fit(diffs)

        # 2. Specs Vocab
        for c in SPEC_COLS:
            vals = df_spec_train.get(c, pd.Series([], dtype="object")).astype(str).str.strip().str.lower()
            cats = pd.Categorical(vals)
            self.spec_vocab[c] = {cat: i for i, cat in enumerate(cats.categories)}
            self.spec_num_classes[c] = len(cats.categories)

        self.is_fitted = True

    def build_patches(self, seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        对单辆车的连续序列 seq (T, C) 进行 patch 切分，
        返回：
          - X_np: (N, C, P)  已经转成模型期望的通道优先格式
          - M_v:  (N,)       patch 级 mask（1=有效，0=padding）
        """
        # 先用你已有的内部函数生成 (N, P, C)
        patches, token_mask = self._sequence_to_patches(seq)
        # 再转成 (N, C, P) 跟 ScaniaPatchDataset 保持一致
        X_np = np.transpose(patches, (0, 2, 1))
        return X_np.astype(np.float32), token_mask.astype(np.int64)

    def _process_histograms(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        对直方图特征做时间差分（per-vehicle）再归一化：
        - 原始直方图是累积计数，这里先对同一辆车相邻时间步做差分，得到“当前步新增直方图计数”；
        - 每个传感器的直方图分量再做行归一化，使每个传感器内部各 bin 之和为 1（若全 0 则保持 0）。
        """
        df_norm = df.copy()

        # 缺失掩码基于原始值（仅用于统计，不影响后续 diff 逻辑）
        hist_raw = df[HIST_COLS]
        missing_mask = hist_raw.isna().astype(np.float32).to_numpy()

        # 1. 用 0 填充缺失，保证差分可计算（负值后面会 clip 掉）
        vals = hist_raw.fillna(0.0).to_numpy(dtype=np.float32)
        vals = np.clip(vals, 0.0, None)

        # 2. 按车辆做时间差分：
        #    diff[t] = vals[t] - vals[t-1]，车辆首个时间步的 diff 设为 0
        diff = np.zeros_like(vals, dtype=np.float32)
        if len(vals) > 1:
            diff[1:] = vals[1:] - vals[:-1]
            vids = df[VID_COL].to_numpy()
            new_car = np.concatenate(([True], vids[1:] != vids[:-1]))
            diff[new_car] = 0.0

        # 3. 累计计数理论上单调递增，若有重置或噪声导致负 diff，直接截断为 0
        diff = np.clip(diff, 0.0, None)

        # 4. 按传感器分组做行归一化（每组 hist 的各 bin 之和为 1）
        #    注意：single-group 内部归一化，保持每个传感器自己的分布含义
        for cols in HIST_GROUPS.values():
            # 找到这些列在 HIST_COLS 中的索引
            idxs = [HIST_COLS.index(c) for c in cols]
            group_vals = diff[:, idxs]  # (N, num_bins)

            s = group_vals.sum(axis=1, keepdims=True)
            s[s == 0.0] = 1.0  # 全 0 行保持 0，不做缩放
            group_vals = group_vals / s

            diff[:, idxs] = group_vals

        # 5. 将归一化后的 diff 写回
        df_norm[HIST_COLS] = diff

        return df_norm[HIST_COLS].to_numpy(dtype=np.float32), missing_mask

    def _process_counters_window(self, df_vid: pd.DataFrame) -> np.ndarray:
        counters_log = np.log1p(df_vid[COUNTER_COLS].fillna(0).to_numpy(dtype=np.float32))
        df_log = pd.DataFrame(counters_log, columns=COUNTER_COLS)

        rolling_mean = df_log.rolling(window=self.counter_window_size, min_periods=1).mean()
        rolling_std = df_log.rolling(window=self.counter_window_size, min_periods=1).std()

        epsilon = 1e-8
        scaled_df = (df_log - rolling_mean) / (rolling_std + epsilon)
        #scaled_df = scaled_df.fillna(method='bfill').fillna(0.0)
        scaled_df = scaled_df.bfill().fillna(0.0)
        return scaled_df.to_numpy(dtype=np.float32)

    def _process_counters(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cnt_missing_mask = df[COUNTER_COLS].isna().astype(np.float32).to_numpy()

        # 1. Windowed Z-Score
        cnt_scaled_list = []
        for _, group_df in df.groupby(VID_COL, sort=False):
            scaled_group = self._process_counters_window(group_df)
            cnt_scaled_list.append(scaled_group)
        cnt_scaled = np.concatenate(cnt_scaled_list, axis=0)
        cnt_scaled[cnt_missing_mask == 1.0] = 0.0

        # 2. Global Diff Scaling
        vids = df[VID_COL].to_numpy()
        counters_raw = df[COUNTER_COLS].fillna(0).to_numpy(dtype=np.float32)
        c_diff = np.zeros_like(counters_raw)
        c_diff[1:] = counters_raw[1:] - counters_raw[:-1]
        new_car = np.concatenate(([True], vids[1:] != vids[:-1]))
        c_diff[new_car] = 0.0

        diff_scaled = self.diff_scaler.transform(c_diff)
        diff_scaled[cnt_missing_mask == 1.0] = 0.0

        return cnt_scaled, diff_scaled, cnt_missing_mask

    def _build_features(self, df_oper: pd.DataFrame, df_spec: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        if not self.is_fitted: raise RuntimeError("Call fit() first.")

        df_sorted = df_oper.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

        # 1. Spec One-Hot Encoding
        df_spec_enc = df_spec.copy()
        spec_onehot_list = []

        # Helper to fetch Spec ID for each row in df_sorted
        # Merge is expensive, so we do map
        # First map VID to Spec Indices
        vid_to_spec_idxs = {}
        # Pre-compute spec indices for each vehicle
        temp_df = df_spec_enc.set_index(VID_COL)

        # We need to ensure we handle all VIDs in df_oper
        # Let's stick to the merge approach for safety, optimization can come later
        df_op_spec = df_sorted[[VID_COL]].merge(df_spec_enc, on=VID_COL, how="left")

        for c in SPEC_COLS:
            vocab = self.spec_vocab[c]
            num_cls = self.spec_num_classes[c]

            # Map string to int index
            s = df_op_spec[c].astype(str).str.strip().str.lower().map(vocab).fillna(0).astype(int)

            # One-hot: (N, num_cls)
            oh = np.eye(num_cls, dtype=np.float32)[s.to_numpy()]
            spec_onehot_list.append(oh)

        specs_onehot = np.concatenate(spec_onehot_list, axis=1)

        # 2. Histograms
        hist_np, hist_mask_np = self._process_histograms(df_sorted)
        print(f"[Missing] Hist: {hist_mask_np.mean():.4f}")

        # 3. Counters
        cnt_np, diff_np, cnt_mask_np = self._process_counters(df_sorted)
        print(f"[Missing] Count: {cnt_mask_np.mean():.4f}")

        # 4. Time & Δt
        # time_step is cumulative operating time for Component X (per vehicle, increasing but not evenly spaced).
        time_vals = df_sorted[TIME_COL].to_numpy(dtype=np.float32)
        time_raw = time_vals.reshape(-1, 1).copy()
        time_np = time_vals.reshape(-1, 1)

        # Δt: difference between consecutive time steps within the same vehicle
        delta_t = np.zeros_like(time_np, dtype=np.float32)
        if len(time_vals) > 1:
            delta_t[1:, 0] = time_vals[1:] - time_vals[:-1]
            vids = df_sorted[VID_COL].to_numpy()
            # reset Δt at vehicle boundaries
            new_car = np.concatenate(([True], vids[1:] != vids[:-1]))
            delta_t[new_car, 0] = 0.0

        # Global scaling for numerical stability: log1p on time and Δt (clipped to non-negative)
        time_np = np.log1p(time_np)
        delta_t = np.log1p(np.clip(delta_t, a_min=0.0, a_max=None))

        # 5. Feature Concatenation
        # [Time(1), DeltaT(1), Hist(97), SpecOneHot(?), Count(8), Diff(8)]
        feat_list = [
            time_np,
            delta_t,
            hist_np,
            specs_onehot,
            cnt_np,
            diff_np,
        ]

        feat_all = np.concatenate(feat_list, axis=1).astype(np.float32)
        return df_sorted, feat_all, time_raw

    def _sequence_to_patches(self, seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T_real, C = seq.shape
        P = self.patch_len
        S = self.stride
        N = self.max_patches
        target_len = self.total_input_len

        padded_seq = np.full((target_len, C), PAD_VALUE, dtype=np.float32)
        if T_real >= target_len:
            padded_seq[:, :] = seq[-target_len:, :]
        else:
            padded_seq[-T_real:, :] = seq

        patches = np.zeros((N, P, C), dtype=np.float32)
        token_mask = np.zeros((N,), dtype=np.int64)

        for i in range(N):
            start = i * S
            end = start + P
            patch_data = padded_seq[start:end, :]
            patches[i] = patch_data
            if not np.all(patch_data == PAD_VALUE):
                token_mask[i] = 1

        # NOTE:
        # We keep time_step and Δt in their global (log1p) scaled form here.
        # Do NOT perform per-patch normalization on the time channels, so that
        # uneven sampling and absolute time information are preserved for the encoder.

        return patches, token_mask

    def build_vehicle_sequences(self, df_oper, df_spec, df_labels, mode='train') -> list[Dict]:
        if not self.is_fitted: raise RuntimeError("Call fit() first.")
        print(f"\n[BuildSeq] Building sequences for {mode}...")

        # 注意：_build_features 必须返回 3 个值 (df, feat, time_raw)
        df_sorted, feat_all, time_raw_all = self._build_features(df_oper, df_spec)

        if mode == 'train':
            label_map = df_labels.set_index(VID_COL)[[TTE_COL, REPAIR_COL]].to_dict('index')
        else:
            label_map = df_labels.set_index(VID_COL)[LABEL_COL].to_dict()

        vehicles = []
        for vid, grp in df_sorted.groupby(VID_COL, sort=False):
            if vid not in label_map: continue

            rows = grp.index.to_numpy()
            seq_data = feat_all[rows]

            # 获取该车的原始时间序列
            seq_time_raw = time_raw_all[rows].reshape(-1)

            if mode == 'train':
                info = label_map[vid]
                end_time = float(info[TTE_COL])
                repair_flag = int(info[REPAIR_COL])
                last_ts = float(seq_time_raw[-1])

                rul = max(0.0, end_time - last_ts) if repair_flag else 0.0
                cls_last = rul_to_class_scalar(rul) if repair_flag else 0

                vehicles.append({
                    "vid": int(vid),
                    "seq": seq_data,
                    "tte": end_time,
                    "repair_flag": repair_flag,
                    "label": np.array([cls_last], dtype=np.float32),
                    "time_raw": seq_time_raw,  # 确保传递这个字段
                })

            else:
                # 验证 / 测试：直接使用官方 labels 文件中的车辆级 class_label（整型类别）
                cls = int(label_map[vid])
                vehicles.append({
                    "vid": int(vid),
                    "seq": seq_data,
                    "label": np.array([cls], dtype=np.int64),
                    "time_raw": seq_time_raw,
                })

        print(f"[BuildSeq] Total: {len(vehicles)}")
        return vehicles


class ScaniaPatchDataset(Dataset):
    def __init__(self,
                 vehicles: list[Dict],
                 preprocessor: ScaniaTransformerPreprocessor,
                 mode: str = "train",
                 tail_frac: float = 1.0,
                 normal_tail_frac: float = 0.0):
        super().__init__()
        self.vehicles = vehicles
        self.preprocessor = preprocessor
        self.mode = mode
        self.tail_frac = tail_frac
        self.normal_tail_frac = normal_tail_frac

    def __len__(self) -> int:
        return len(self.vehicles)

    def __getitem__(self, idx: int):
        item = self.vehicles[idx]
        seq_full: np.ndarray = item["seq"]
        vid_int: int = int(item["vid"])

        if self.mode == "train":
            tte = float(item["tte"])
            repair_flag = int(item["repair_flag"])
            T = seq_full.shape[0]
            # 最小长度：至少保证 1 个 Patch 的视野
            # 如果序列本身就短，取 T
            min_len = min(self.preprocessor.patch_len, T)

            if repair_flag == 1:
                # =========================================================
                # 【核心修正】故障车强制采样策略
                # 目标：既然 Sampler 把它选进来了，我们就必须返回一个故障样本(Class > 0)
                # 否则 Sampler 的工作就白费了。
                # =========================================================

                # 1. 计算所有时刻的类别
                time_seq = item["time_raw"]  # 确保你的 build_vehicle_sequences 返回了 time_raw
                rul_all = np.maximum(0.0, tte - time_seq)
                cls_all = np.array([rul_to_class_scalar(r) for r in rul_all], dtype=np.int64)

                # 2. 找到属于 Class 1,2,3,4 的索引范围
                faulty_indices = np.where(cls_all > 0)[0]

                if len(faulty_indices) > 0:
                    fault_start_idx = faulty_indices[0]
                    # 必须包含至少 min_len 长度
                    k_min = max(min_len, fault_start_idx + 1)

                    if k_min >= T:
                        k = T
                    else:
                        # 使用三角分布，mode=T，强迫采样点极其靠近 T (故障最严重时刻)
                        k = int(random.triangular(k_min, T, T))
                else:
                    k = T

                k = max(k, min_len)
                seq_use = seq_full[:k, :]
                label_val = int(cls_all[k - 1])

            else:
                seq_use = seq_full
                label_val = 0
        else:
            # Val/Test
            seq_use = seq_full
            label_val = int(item["label"][0])

        # Patching
        X_v, M_v = self.preprocessor._sequence_to_patches(seq_use)
        X_np = np.transpose(X_v, (0, 2, 1))

        return (
            torch.from_numpy(X_np.astype(np.float32)),
            torch.from_numpy(M_v.astype(np.int64)),
            torch.tensor(label_val, dtype=torch.long),
            torch.tensor(vid_int, dtype=torch.long),
        )