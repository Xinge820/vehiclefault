import unicodedata
import os
from pathlib import Path

import joblib
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import torch
from torch.utils.data import Dataset
import random
# =========================================================
# 7. PatchTST 输入预处理（EV 版，基础款）
#    - 目标：df(time-series) -> seq(T,C) -> patches(N,C,P) + mask(N,)
#    - 标签：用未来 lookahead 窗口内报警按优先级映射到 7 类（future_label）
# =========================================================

# Patch 参数（与模型端对齐）
PATCH_LEN = 4
PATCH_STRIDE = 2
MAX_NUM_PATCHES = 64  # 你也可以改成 24，更快但上下文更短
PAD_VALUE = -99.0     # 必须与模型端对齐


class EVTransformerPreprocessor:
    """EV 数据预处理器（基础版，尽量少防护）：

    Fit（训练集）：
    - 使用 PreprocessStats 里拟合得到的 scaler / medians / cat_vocab

    Transform（单车）：
    - 时间特征：t_pos / delta_t（秒级 -> log1p）
    - 数值特征：median 填补 + StandardScaler
    - 类别特征：one-hot（按 cat_vocab，未知->UNK，缺失->NA）
    - 报警特征：6 组 fault_group + alarm_any（共 7 维）

    Patchify：
    - 输入 seq (T,C) -> (N,P,C) -> (N,C,P)
    - patch mask：全 PAD_VALUE 的 patch 记为 0，否则 1
    """

    def __init__(self,
                 stats: PreprocessStats,
                 patch_len: int = PATCH_LEN,
                 stride: int = PATCH_STRIDE,
                 max_patches: int = MAX_NUM_PATCHES):
        self.stats = stats
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.max_patches = int(max_patches)
        self.total_input_len = (self.max_patches - 1) * self.stride + self.patch_len

    @staticmethod
    def _label_from_future_df(df_future: pd.DataFrame) -> int:
        """用你现有规则 future_label 产生 0..6 标签。"""
        y, _ = future_label(df_future, BASE_CLASS_NAMES.copy())
        return int(y)

    def build_features(self, df: pd.DataFrame) -> np.ndarray:
        """单车 df -> seq 特征矩阵 (T, C)。df 必须已包含 time 且已按 time 排序/可排序。"""
        if not self.stats.is_fitted:
            raise RuntimeError("PreprocessStats is not fitted. Call stats.fit() first.")

        if len(df) == 0:
            return np.zeros((0, 0), dtype=np.float32)

        # 1) 按时间排序（基础款：只做排序，不做 gap 修复）
        if not df["time"].is_monotonic_increasing:
            df = df.sort_values("time").reset_index(drop=True)

        T = len(df)

        # 2) 时间特征：t_pos / delta_t（秒 -> log1p）
        t0 = df["time"].iloc[0]
        t_sec = (df["time"] - t0).dt.total_seconds().to_numpy(dtype=np.float32).reshape(-1, 1)
        dt = np.zeros_like(t_sec, dtype=np.float32)
        if T > 1:
            dt[1:, 0] = t_sec[1:, 0] - t_sec[:-1, 0]

        t_pos = np.log1p(t_sec).astype(np.float32)
        delta_t = np.log1p(dt).astype(np.float32)

        # 3) 数值特征：median 填补 + scaler
        num_df = df.reindex(columns=NUMERIC_COLS).apply(pd.to_numeric, errors="coerce")
        num_df = num_df.fillna(self.stats.num_medians)
        x_num = self.stats.scaler.transform(num_df.values).astype(np.float32)

        # 4) 类别特征：one-hot（UNK/NA）
        cat_blocks = []
        for c in CAT_COLS:
            vocab = self.stats.cat_vocab[c]
            raw = df.get(c, pd.Series(["NA"] * T)).fillna("NA").astype(str)
            raw = raw.where(raw.isin(vocab), other="UNK")
            cat_vals = pd.Categorical(raw, categories=vocab)
            oh = pd.get_dummies(cat_vals).to_numpy(dtype=np.float32)
            cat_blocks.append(oh)
        x_cat = np.concatenate(cat_blocks, axis=1) if cat_blocks else np.zeros((T, 0), dtype=np.float32)

        # 5) 报警组特征：6 组 + any（更稳，不直接用几十个 alarm）
        grp = np.zeros((T, len(FAULT_PRIORITY)), dtype=np.float32)
        for gi, g in enumerate(FAULT_PRIORITY):
            cols = [c for c in FAULT_GROUPS[g] if c in df.columns]
            if cols:
                v = (df[cols].fillna(0).astype(float).to_numpy() > 0).any(axis=1).astype(np.float32)
                grp[:, gi] = v
        any_alarm = (grp.sum(axis=1, keepdims=True) > 0).astype(np.float32)

        # 6) 拼接最终特征
        feat = np.concatenate([t_pos, delta_t, x_num, x_cat, grp, any_alarm], axis=1).astype(np.float32)
        return feat

    def _sequence_to_patches(self, seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """seq(T,C) -> patches(N,P,C) + token_mask(N,)"""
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
            s = i * S
            e = s + P
            patch_data = padded_seq[s:e, :]
            patches[i] = patch_data
            if not np.all(patch_data == PAD_VALUE):
                token_mask[i] = 1

        return patches, token_mask

    def build_patches(self, seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (N,C,P) 与 patch mask (N,)"""
        patches, token_mask = self._sequence_to_patches(seq)      # (N,P,C)
        X_np = np.transpose(patches, (0, 2, 1))                   # (N,C,P)
        return X_np.astype(np.float32), token_mask.astype(np.int64)

# =========================================================
# 0. pandas 显示与告警配置
# =========================================================
pd.options.mode.chained_assignment = None
pd.set_option("display.max_columns", None)

# =========================================================
# 1. 字段映射与特征列定义
#    - 目的：统一不同来源 CSV/Parquet 的中文表头 → 英文标准表头
# =========================================================
COLUMN_MAP = {
    "ID": "id", "TIME": "time", "数据采集时间": "collect_time",
    "车辆状态": "vehicle_state", "充电状态": "charge_state", "运行模式": "operation_mode",
    "车速(km/h)": "speed_kmh", "里程(km)": "odometer_km",
    "总电压(V)": "total_voltage_v", "总电流(A)": "total_current_a",
    "SOC": "soc", "绝缘电阻(MΩ)": "insulation_resistance_mohm",
    "DC-DC状态": "dcdc_state", "挡位": "gear",
    "最高电压电池子系统号": "max_voltage_pack_index", "最高电压电池单体代号": "max_voltage_cell_index",
    "电池单体电压最高值": "cell_voltage_max", "最低电压电池子系统号": "min_voltage_pack_index",
    "最低电压电池单体代号": "min_voltage_cell_index", "电池单体电压最低值": "cell_voltage_min",
    "最高温度子系统号": "max_temp_pack_index", "最高温度探针号": "max_temp_probe_index",
    "最高温度值": "temp_max", "最低温度子系统号": "min_temp_pack_index",
    "最低温度探针号": "min_temp_probe_index", "最低温度值": "temp_min",
    "可充电储能装置故障总数N1": "ess_fault_count", "可充电储能装置故障代码列表": "ess_fault_codes",
    "最高报警等级": "alarm_level", "通用报警标志": "alarm_general",
    "温度差异报警": "alarm_temp_diff", "电池高温报警": "alarm_battery_overheat",
    "车载储能装置类型过压报警": "alarm_overvoltage", "车载储能装置类型欠压报警": "alarm_undervoltage",
    "SOC 低报警": "alarm_soc_low", "单体电池过压报警": "alarm_cell_overvoltage",
    "单体电池欠压报警": "alarm_cell_undervoltage", "SOC 过高报警": "alarm_soc_high",
    "SOC 跳变报警": "alarm_soc_jump", "可充电储能系统不匹配报警": "alarm_system_mismatch",
    "电池单体一致性差报警": "alarm_cell_inconsistency", "绝缘报警": "alarm_insulation",
    "DC-DC 温度报警": "alarm_dcdc_temp", "制动系统报警": "alarm_brake",
    "DC-DC 状态报警": "alarm_dcdc_state", "驱动电机控制器温度报警": "alarm_motor_ctrl_temp",
    "高压互锁状态报警": "alarm_hv_interlock", "驱动电机温度报警": "alarm_motor_temp",
    "车载储能装置类型过充": "alarm_overcharge",
    "车载储能装置类型过充1": "alarm_overcharge",
}

# 连续数值特征：后续会做缺失值填补（median）+ 标准化（StandardScaler）
NUMERIC_COLS = [
    "speed_kmh", "odometer_km", "total_voltage_v", "total_current_a", "soc",
    "insulation_resistance_mohm", "cell_voltage_max", "cell_voltage_min", "temp_max", "temp_min"
]

# 离散类别特征：通常用于 one-hot（本文件只负责统计 vocab，不做建模输入拼接）
CAT_COLS = ["vehicle_state", "charge_state", "operation_mode"]

# =========================================================
# 2. 故障标签规则（用于把未来窗口的报警映射成一个类别）
#    - 你可以把它理解为“规则标注器”
# =========================================================
FAULT_PRIORITY = [
    "insulation_fault", "voltage_fault", "thermal_fault",
    "soc_fault", "consistency_fault", "dcdc_motor_fault"
]

FAULT_GROUPS = {
    "insulation_fault": ["alarm_insulation"],
    "voltage_fault": ["alarm_overvoltage", "alarm_undervoltage", "alarm_cell_overvoltage", "alarm_cell_undervoltage"],
    "thermal_fault": ["alarm_battery_overheat", "alarm_temp_diff", "alarm_dcdc_temp", "alarm_motor_temp", "alarm_motor_ctrl_temp"],
    "soc_fault": ["alarm_soc_jump", "alarm_soc_high", "alarm_soc_low"],
    "consistency_fault": ["alarm_cell_inconsistency"],
    "dcdc_motor_fault": ["alarm_dcdc_state", "alarm_motor_ctrl_temp", "alarm_motor_temp"],
}

# 固定 7 类：normal + 6 类故障
BASE_CLASS_NAMES = ["normal"] + FAULT_PRIORITY


# =========================================================
# 3. 小工具：中文表头归一化
#    - 解决全角/半角、空格、括号不一致等问题
# =========================================================
def normalize_cn(col: str) -> str:
    col = unicodedata.normalize("NFKC", str(col))
    return col.replace("（", "(").replace("）", ")").replace(" ", "").strip()


# =========================================================
# 4. 读取单车文件（仅支持 CSV）并统一列名
# =========================================================
def read_vehicle_table(path: str | Path) -> pd.DataFrame:
    """读取车辆 CSV 并统一列名（基础版）。

    - 仅做一次 `pd.read_csv`（默认编码/默认解析）
    - 统一表头：normalize_cn
    - 去除重复列名
    - 中文列名映射为英文标准列名

    说明：如果你的数据存在编码问题/坏行问题，再回到“增强版”读取策略。
    """
    path = Path(path)

    df = pd.read_csv(path, low_memory=False)
    df.columns = [normalize_cn(c) for c in df.columns]
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    return df.rename(columns=COLUMN_MAP)


# =========================================================
# 5. 最小化读取：只读需要的列 + 时间列清洗
#    - 用于提速（大文件非常关键）
# =========================================================
def build_frame_min(path: str | Path, required_en_cols: list[str]) -> pd.DataFrame:
    """基础版读取：全量读 CSV → 时间清洗 → 再截取需要的列。

    清洗动作
    - time/collect_time → time
    - time 转 datetime
    - 丢弃 time 为空的行
    - 确保 time 单调递增（必要时排序）

    返回
    - 仅包含：time + required_en_cols 中实际存在的列
    """
    path = Path(path)

    # 1) 全量读取并统一列名
    df = read_vehicle_table(path)

    # 2) 统一时间列
    if "time" in df.columns:
        time_src = df["time"]
    elif "collect_time" in df.columns:
        time_src = df["collect_time"]
    else:
        raise ValueError(f"No time/collect_time column after rename. cols={list(df.columns)[:50]}")

    # 3) 时间清洗
    df["time"] = pd.to_datetime(time_src, errors="coerce")
    df = df.dropna(subset=["time"]).reset_index(drop=True)
    if not df["time"].is_monotonic_increasing:
        df = df.sort_values("time").reset_index(drop=True)

    # 4) 截取需要列（外加 time）
    keep = ["time"] + [c for c in required_en_cols if c in df.columns and c != "time"]
    return df[keep].copy()


# =========================================================
# 6. 规则标签：未来窗口报警 → 类别
# =========================================================
def future_label(df_future: pd.DataFrame, class_names: list[str] | None = None):
    """根据未来窗口 df_future 的报警字段，生成单标签类别。

    - 按 FAULT_PRIORITY 顺序匹配（优先级越靠前越先命中）
    - 若未来窗口内某类报警出现（>0）则返回该类 idx
    - 否则返回 0 (normal)

    返回
    - y: int (0..6)
    - class_names: list[str]
    """
    class_names = class_names if class_names is not None else BASE_CLASS_NAMES.copy()

    for idx, g in enumerate(FAULT_PRIORITY, 1):
        cols = [c for c in FAULT_GROUPS[g] if c in df_future.columns]
        if cols and df_future[cols].fillna(0).astype(float).sum().sum() > 0:
            return idx, class_names

    return 0, class_names


# =========================================================
# 7. 训练集统计量（纯数据处理，不涉及建模）
# =========================================================
class PreprocessStats:
    """训练集统计量：

    - 数值列：中位数（用于缺失值填补）
    - StandardScaler：用于标准化
    - 类别列：词表（用于后续 one-hot / embedding）
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.num_medians: pd.Series | None = None
        self.cat_vocab: dict[str, list[str]] = {c: [] for c in CAT_COLS}
        self.is_fitted = False

    def fit(self, manifest: pd.DataFrame, sample_frac: float = 1.0):
        """从 manifest 里的车辆文件中统计全局统计量。

        参数
        - manifest: 至少包含一列 path
        - sample_frac: <1 时随机采样部分车辆用于加速（调参阶段很常用）
        """
        vocab_sets = {c: set() for c in CAT_COLS}
        num_chunks = []

        if sample_frac < 1.0:
            manifest = manifest.sample(frac=sample_frac, random_state=42)

        req_cols = list(NUMERIC_COLS) + list(CAT_COLS)

        for _, r in tqdm(manifest.iterrows(), total=len(manifest), desc="fit-stats"):
            try:
                df = build_frame_min(r.path, required_en_cols=req_cols)

                # 统计类别词表
                for c in CAT_COLS:
                    if c in df.columns:
                        vocab_sets[c].update(df[c].dropna().astype(str).unique())

                # 收集数值列用于拟合 scaler
                num_chunks.append(df.reindex(columns=NUMERIC_COLS).apply(pd.to_numeric, errors="coerce"))
            except Exception as e:
                print(f"skip {r.path}: {e}")

        if not num_chunks:
            raise ValueError("no numeric data")

        full_num = pd.concat(num_chunks, ignore_index=True)

        # 中位数用于缺失填补
        self.num_medians = full_num.median()

        # 用“填补后”的数据拟合 scaler
        self.scaler.fit(full_num.fillna(self.num_medians).values)

        # 类别词表：加上 NA/UNK 作为保留位
        for c in CAT_COLS:
            self.cat_vocab[c] = ["NA", "UNK"] + sorted(vocab_sets[c])

        self.is_fitted = True

    def save(self, path: str | Path):
        """保存统计量到磁盘（joblib）。"""
        joblib.dump(self, str(path))

    @staticmethod
    def load(path: str | Path) -> "PreprocessStats":
        """从磁盘加载统计量（joblib）。"""
        return joblib.load(str(path))


# =========================================================
# 8. 构建 manifest（扫描数据根目录）
# =========================================================
def build_manifest(root: str | Path) -> pd.DataFrame:
    """扫描数据目录并生成清单。

    目录结构假设：
    dataset_root/
      A车企/
        vehicle1.csv
      B车企/
        vehicle2.csv ...

    返回字段：company / vehicle_id / path
    """
    root = Path(root)
    rec = []

    for comp in root.iterdir():
        if not comp.is_dir():
            continue

        for ext in ["csv"]:
            for fp in comp.glob(f"vehicle*.{ext}"):
                rec.append({
                    "company": comp.name,
                    "vehicle_id": fp.stem,
                    "path": str(fp),
                })

    return pd.DataFrame(rec)

# =========================================================
# 9. EV Patch Dataset（窗口采样 + future_label + patchify）
# =========================================================
class EVPatchDataset(Dataset):
    """把每辆车的全序列当作一个 item，然后在 __getitem__ 内采样一个“截至时刻 end”的历史，
    标签来自未来 lookahead 窗口（end : end+lookahead）。

    返回：
      - X: (N, C, P)
      - M: (N,)
      - y: int64 (0..6)
      - vid: int64
    """

    def __init__(self,
                 manifest: pd.DataFrame,
                 stats: PreprocessStats,
                 lookahead: int = 12,
                 mode: str = "train",
                 patch_len: int = PATCH_LEN,
                 patch_stride: int = PATCH_STRIDE,
                 max_patches: int = MAX_NUM_PATCHES,
                 sample_end_bias: str = "tail",  # "tail" | "uniform"
                 seed: int = 42):
        super().__init__()
        self.manifest = manifest.reset_index(drop=True)
        self.stats = stats
        self.lookahead = int(lookahead)
        self.mode = str(mode)
        self.pp = EVTransformerPreprocessor(stats, patch_len=patch_len, stride=patch_stride, max_patches=max_patches)
        self.sample_end_bias = str(sample_end_bias)
        self.rng = random.Random(int(seed))

    def __len__(self) -> int:
        return len(self.manifest)

    def _read_one_vehicle(self, path: str) -> pd.DataFrame:
        # 需要读取：time + 数值 + 类别 + 报警列（用于未来窗口打标）
        alarm_cols = sorted({c for g in FAULT_PRIORITY for c in FAULT_GROUPS.get(g, [])})
        req = ["time"] + list(NUMERIC_COLS) + list(CAT_COLS) + alarm_cols
        df = build_frame_min(path, required_en_cols=req)

        # build_frame_min 已经做了 time 解析与排序（基础款版本）
        # 这里再确保一次
        if "time" not in df.columns:
            raise ValueError(f"no time column in {path}")
        if not df["time"].is_monotonic_increasing:
            df = df.sort_values("time").reset_index(drop=True)
        return df

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        vid_raw = row.vehicle_id
        vid_int = int(vid_raw) if str(vid_raw).isdigit() else 0

        df = self._read_one_vehicle(str(row.path))
        T = len(df)

        # 至少要能形成：历史 >= 1个patch视野，未来 >= lookahead
        min_hist = min(self.pp.patch_len, T)
        max_end = T - self.lookahead
        if max_end <= 1:
            # 过短：退化为用全部历史，未来为空则标签=0
            feat = self.pp.build_features(df)
            X, M = self.pp.build_patches(feat)
            y = 0
            return (
                torch.from_numpy(X),
                torch.from_numpy(M),
                torch.tensor(int(y), dtype=torch.long),
                torch.tensor(vid_int, dtype=torch.long),
            )

        # 采样一个 end（历史截止点）
        if self.mode == "train":
            if self.sample_end_bias == "tail":
                # 三角分布偏向尾部（更接近告警发生前后）
                end = int(self.rng.triangular(min_hist, max_end, max_end))
            else:
                end = self.rng.randint(min_hist, max_end)
        else:
            # val/test：固定取尾部（可复现）
            end = max_end

        end = max(min_hist, min(end, max_end))

        # 历史 df 与未来 df
        df_hist = df.iloc[:end].copy()
        df_future = df.iloc[end:end + self.lookahead].copy()

        # 特征与标签
        feat = self.pp.build_features(df_hist)
        y = self.pp._label_from_future_df(df_future)

        # patchify（内部会自动 pad/截断到 total_input_len）
        X, M = self.pp.build_patches(feat)

        return (
            torch.from_numpy(X),
            torch.from_numpy(M),
            torch.tensor(int(y), dtype=torch.long),
            torch.tensor(vid_int, dtype=torch.long),
        )