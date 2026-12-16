"""
Scania APS 故障数据集预处理脚本
================================
数据集背景：
    Scania 重型卡车空气压力系统（APS）故障检测，2016 IDA 工业挑战赛数据集。
    APS 为制动、换挡提供压缩空气，APS 故障可能导致卡车在路上抛锚。

任务类型：
    二分类（Binary Classification）
    - 正类（pos=1）：APS 系统特定部件故障
    - 负类（neg=0）：非 APS 系统故障（两类卡车均有故障，区别在于是否是 APS）

评估指标（来自 dataset_analysis.ipynb）：
    主指标：Total_Cost = 10 × FP + 500 × FN（不对称代价，FN 代价是 FP 的 50 倍）
    漏报（FN）代价极高 → 最优决策阈值远低于 0.5（约 0.1~0.3）

数据集规格：
    训练集：60,000 样本（neg=59,000，pos=1,000，不平衡比 ≈ 59:1）
    测试集：16,000 样本（官方预划分，直接作为 hold-out 测试集）
    特征数：170（全部匿名化）+ 1 类别列 = 171 列
    缺失值：字符串 'na'（CSV 前 20 行为 GNU 许可证文本，需 skiprows=20）

分析关键结论（来自 dataset_analysis.ipynb）：
    1. Sentinel 值：ac_000(9468条)/dq_000/ad_000/cf_000/co_000 含 ≈2^31 哨兵值，
       需替换为 NaN（系统用于标记传感器未激活/数据溢出的占位标记）
    2. 缺失机制：缺失本身有物理含义（传感器未激活），应为高缺失特征生成缺失指示变量
    3. 高度冗余：bu_000 = cq_000 = bv_000（Spearman r=1.000），保留 bu_000，删除另外两个
    4. 直方图分组：7 组（ag/ay/az/ba/cn/cs/ee），各 10 bins，同组内高度相关
    5. 零值率：56 个特征中位数为 0（高度稀疏），计数器特征呈极度右偏
    6. 无 Winsorization：计数器特征的极值是真实高负荷工况信号，不应截断
    7. Log1p 变换：仅用于线性/MLP 模型（偏度 > 10 的特征数量众多）
    8. 不平衡处理：scale_pos_weight=59（XGBoost/LGB）或 class_weight='balanced'（RF）

预处理流水线（14 步）：
    ① 加载数据（train + test，skiprows=20，na_values='na'）
    ② 标签编码（pos→1，neg→0）
    ③ 删除训练集重复行
    ④ 替换 Sentinel 值（> 2e9 → NaN）
    ⑤ 删除高缺失率特征（默认阈值：缺失率 > 80%）
    ⑥ 添加缺失指示变量（缺失率 > 5% 的特征）
    ⑦ 添加直方图聚合特征（sum / argmax / entropy，按组）
    ⑧ 删除冗余特征（完全重复的 cq_000 / bv_000）
    ⑨ 缺失值插补（中位数，仅 fit 于训练集）
    ⑩ 可选：log1p 变换（线性/MLP 模型时使用）
    ⑪ 分层切分训练集 → 训练子集 + 验证集（默认 80/20）
    ⑫ 可选：不平衡处理（SMOTE / 欠采样 / 混合，仅作用于训练子集）
    ⑬ 可选：特征缩放（Standard / Robust，仅 fit 于训练子集）
    ⑭ 保存处理后的数据集 + 元信息 JSON
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import confusion_matrix

warnings.filterwarnings('ignore')


class NumpyEncoder(json.JSONEncoder):
    """将 numpy 数值类型转换为 Python 原生类型，避免 JSON 序列化报错。"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ─────────────────────────────────────────────
# 路径与常量
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, '..', 'dataset', 'scaniaAPS')
OUTPUT_DIR  = os.path.join(BASE_DIR, 'processed')
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, 'aps_failure_training_set.csv')
TEST_PATH  = os.path.join(DATA_DIR, 'aps_failure_test_set.csv')

# CSV 文件头部为 GNU 许可证文本（前 20 行），数据从第 21 行起
SKIPROWS  = 20
NA_VALUES = 'na'

# 目标列
TARGET_COL = 'class'

# 业务代价常数（来自数据集说明文件）
COST_FP = 10    # Cost_1：误报（FP）→ 技师不必要地检查卡车
COST_FN = 500   # Cost_2：漏报（FN）→ 故障卡车上路，可能引发抛锚

# Sentinel 值阈值：≥ 2e9 的值视为系统占位标记（≈ INT32 边界 2,130,706,432）
# 受影响特征（来自 dataset_analysis 分析）：ac_000(9468条), dq_000, ad_000, cf_000, co_000
SENTINEL_THRESHOLD = 2e9

# 缺失率 > 此阈值的特征直接删除（信息量极低）
HIGH_MISSING_DROP_THRESHOLD = 0.80

# 缺失率 > 此阈值时生成缺失指示变量（捕获「缺失本身是信号」的信息）
MISSING_INDICATOR_THRESHOLD = 0.05

# 完全冗余特征（r=1.000，来自 dataset_analysis 相关性分析）
# bu_000 = cq_000 = bv_000（Spearman r=1.000），保留 bu_000
REDUNDANT_FEATURES = ['cq_000', 'bv_000']

# 7 组直方图特征（identifier → 10 bins：_000~_009）
# 来源：dataset_analysis.ipynb 第 4 节识别结果
HIST_GROUPS = {
    'ag': [f'ag_{i:03d}' for i in range(10)],  # 可能是空气压力相关的分段统计
    'ay': [f'ay_{i:03d}' for i in range(10)],  # 可能是某类操作时长直方图
    'az': [f'az_{i:03d}' for i in range(10)],
    'ba': [f'ba_{i:03d}' for i in range(10)],
    'cn': [f'cn_{i:03d}' for i in range(10)],
    'cs': [f'cs_{i:03d}' for i in range(10)],
    'ee': [f'ee_{i:03d}' for i in range(10)],  # 轻微分布漂移（train vs test KS p<0.05）
}


# ─────────────────────────────────────────────
# Step ①：数据加载
# ─────────────────────────────────────────────
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    加载训练集与测试集。
    - skiprows=20：跳过 CSV 头部的 GNU 许可证文本
    - na_values='na'：将字符串 'na' 解析为 NaN
    返回：(train_df, test_df)，均含 'class' 列
    """
    print('[Step 1] 加载数据...')
    train = pd.read_csv(TRAIN_PATH, skiprows=SKIPROWS, na_values=NA_VALUES)
    test  = pd.read_csv(TEST_PATH,  skiprows=SKIPROWS, na_values=NA_VALUES)

    print(f'  训练集: {train.shape}  （neg={( train[TARGET_COL]=="neg").sum()}, '
          f'pos={(train[TARGET_COL]=="pos").sum()}）')
    print(f'  测试集: {test.shape}  （neg={(test[TARGET_COL]=="neg").sum()}, '
          f'pos={(test[TARGET_COL]=="pos").sum()}）')
    return train, test


# ─────────────────────────────────────────────
# Step ②：标签编码
# ─────────────────────────────────────────────
def encode_label(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    将字符串类别编码为整数。
    neg → 0（非 APS 故障）
    pos → 1（APS 故障，目标正类）
    返回：(X_df, y_series)，X_df 不含 TARGET_COL
    """
    label_map = {'neg': 0, 'pos': 1}
    y = df[TARGET_COL].map(label_map).astype(int)
    X = df.drop(columns=[TARGET_COL])
    return X, y


# ─────────────────────────────────────────────
# Step ③：删除重复行（仅训练集）
# ─────────────────────────────────────────────
def drop_duplicates(X: pd.DataFrame, y: pd.Series,
                    name: str = 'train') -> tuple[pd.DataFrame, pd.Series]:
    """
    删除完全重复的行。测试集不做此操作（避免行数对不齐）。
    """
    before = len(X)
    dup_mask = X.duplicated(keep='first')
    X = X[~dup_mask].reset_index(drop=True)
    y = y[~dup_mask].reset_index(drop=True)
    removed = before - len(X)
    print(f'[Step 3] {name} 删除重复行: {removed} 行  剩余: {len(X)}')
    return X, y


# ─────────────────────────────────────────────
# Step ④：替换 Sentinel 值
# ─────────────────────────────────────────────
def replace_sentinel(X: pd.DataFrame,
                     threshold: float = SENTINEL_THRESHOLD) -> pd.DataFrame:
    """
    将 > threshold 的值替换为 NaN。
    这些超大值（≈ 2^31）是系统用于标记「传感器未激活/数据溢出」的哨兵，
    不代表真实测量值，若保留会严重污染树分裂点和统计量。

    受影响特征（dataset_analysis 识别）：
      ac_000（9468 条 sentinel）、dq_000、ad_000、cf_000、co_000
    """
    sentinel_mask = X > threshold
    n_cells = sentinel_mask.sum().sum()
    n_rows  = sentinel_mask.any(axis=1).sum()
    n_cols  = (sentinel_mask.sum() > 0).sum()

    X = X.copy()
    X[sentinel_mask] = np.nan

    print(f'[Step 4] 替换 Sentinel 值（> {threshold:.0e}）: '
          f'{n_cells} 个单元格  涉及 {n_rows} 行 / {n_cols} 列 → 替换为 NaN')
    return X


# ─────────────────────────────────────────────
# Step ⑤：删除高缺失率特征
# ─────────────────────────────────────────────
def drop_high_missing(X_train: pd.DataFrame, X_test: pd.DataFrame,
                      threshold: float = HIGH_MISSING_DROP_THRESHOLD
                      ) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    删除训练集中缺失率 > threshold 的特征（在训练集上计算，同步删除测试集中的对应列）。
    阈值设 0.80：缺失 > 80% 的特征几乎不含信息，且填充后大部分为相同值。

    返回：(X_train_dropped, X_test_dropped, dropped_cols)
    """
    miss_rate_train = X_train.isnull().mean()
    drop_cols = miss_rate_train[miss_rate_train > threshold].index.tolist()

    X_train = X_train.drop(columns=drop_cols)
    X_test  = X_test.drop(columns=[c for c in drop_cols if c in X_test.columns])

    print(f'[Step 5] 删除高缺失率特征（>{threshold*100:.0f}%）: '
          f'{len(drop_cols)} 列  剩余: {X_train.shape[1]} 列')
    if drop_cols:
        print(f'         被删除: {drop_cols}')
    return X_train, X_test, drop_cols


# ─────────────────────────────────────────────
# Step ⑥：添加缺失指示变量
# ─────────────────────────────────────────────
def add_missing_indicators(X_train: pd.DataFrame, X_test: pd.DataFrame,
                           threshold: float = MISSING_INDICATOR_THRESHOLD
                           ) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    对训练集缺失率 > threshold 的特征，新增 {feature}_missing 二元指示列（1=缺失，0=非缺失）。
    物理意义：传感器未激活 ≠ 传感器读数为 0，缺失状态本身可能是 APS 故障的判别信号。
    仅用训练集的缺失率来决定哪些列需要指示变量（避免数据泄漏）。

    返回：(X_train_with_indicators, X_test_with_indicators, indicator_cols)
    """
    miss_rate_train = X_train.isnull().mean()
    ind_source_cols = miss_rate_train[miss_rate_train > threshold].index.tolist()

    indicator_cols = []
    for col in ind_source_cols:
        ind_name = f'{col}_missing'
        X_train[ind_name] = X_train[col].isnull().astype(np.int8)
        X_test[ind_name]  = X_test[col].isnull().astype(np.int8)
        indicator_cols.append(ind_name)

    print(f'[Step 6] 添加缺失指示变量（缺失率 >{threshold*100:.0f}%）: '
          f'{len(indicator_cols)} 列  总列数: {X_train.shape[1]}')
    return X_train, X_test, indicator_cols


# ─────────────────────────────────────────────
# Step ⑦：直方图聚合特征
# ─────────────────────────────────────────────
def add_histogram_aggregates(X_train: pd.DataFrame,
                             X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    对 7 组直方图特征（ag/ay/az/ba/cn/cs/ee）新增聚合列：
      - {group}_sum    : 该组所有分箱的计数之和（总事件数）
      - {group}_argmax : 数值最大的分箱索引（最高频分箱，代表主要工况区间）
      - {group}_entropy: 归一化香农熵（分布均匀程度，工况多样性指标）

    这些聚合特征将组内 10 维的分布信息压缩为 3 个标量，
    在不增加太多维度的情况下提供直方图形状信息，辅助树模型决策。
    注意：只在当前数据集中存在的分箱列上计算，缺失分箱按 0 处理。

    返回：(X_train_agg, X_test_agg, new_agg_cols)
    """
    new_cols = []

    for group_name, bin_cols in HIST_GROUPS.items():
        # 只取当前数据集中实际存在的分箱列
        exist_cols_tr = [c for c in bin_cols if c in X_train.columns]
        exist_cols_te = [c for c in bin_cols if c in X_test.columns]

        if not exist_cols_tr:
            continue  # 该组所有列已被删除（缺失率过高），跳过

        # ── sum：各分箱计数之和 ──
        sum_col = f'{group_name}_sum'
        X_train[sum_col] = X_train[exist_cols_tr].fillna(0).sum(axis=1)
        X_test[sum_col]  = X_test[exist_cols_te].fillna(0).sum(axis=1) if exist_cols_te else 0
        new_cols.append(sum_col)

        # ── argmax：最大计数分箱的索引（0~9）──
        argmax_col = f'{group_name}_argmax'
        X_train[argmax_col] = X_train[exist_cols_tr].fillna(0).values.argmax(axis=1)
        X_test[argmax_col]  = (X_test[exist_cols_te].fillna(0).values.argmax(axis=1)
                                if exist_cols_te else 0)
        new_cols.append(argmax_col)

        # ── entropy：归一化香农熵 ──
        entropy_col = f'{group_name}_entropy'
        def _row_entropy(arr_2d):
            """逐行计算归一化香农熵，sum=0 的行返回 0。"""
            row_sum = arr_2d.sum(axis=1, keepdims=True)
            safe_sum = np.where(row_sum == 0, 1, row_sum)  # 避免除以 0
            prob = arr_2d / safe_sum
            # 避免 log(0)
            log_prob = np.where(prob > 0, np.log2(prob + 1e-12), 0)
            entropy = -(prob * log_prob).sum(axis=1)
            # 归一化到 [0, 1]（最大熵 = log2(n_bins)）
            n_bins = arr_2d.shape[1]
            return entropy / np.log2(n_bins) if n_bins > 1 else np.zeros(len(entropy))

        X_train[entropy_col] = _row_entropy(
            X_train[exist_cols_tr].fillna(0).values)
        X_test[entropy_col] = (_row_entropy(X_test[exist_cols_te].fillna(0).values)
                               if exist_cols_te else 0)
        new_cols.append(entropy_col)

    print(f'[Step 7] 添加直方图聚合特征: {len(new_cols)} 列  总列数: {X_train.shape[1]}')
    return X_train, X_test, new_cols


# ─────────────────────────────────────────────
# Step ⑧：删除冗余特征
# ─────────────────────────────────────────────
def drop_redundant_features(X_train: pd.DataFrame,
                             X_test: pd.DataFrame,
                             extra_drops: list = None
                             ) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    删除分析确认完全冗余的特征。
    默认删除：cq_000 / bv_000（与 bu_000 Spearman r=1.000，完全重复）

    extra_drops: 用户自定义追加删除的列名（可选）
    """
    to_drop = list(REDUNDANT_FEATURES)
    if extra_drops:
        to_drop += [c for c in extra_drops if c not in to_drop]

    # 只删除实际存在的列
    to_drop_tr = [c for c in to_drop if c in X_train.columns]
    to_drop_te = [c for c in to_drop if c in X_test.columns]

    X_train = X_train.drop(columns=to_drop_tr)
    X_test  = X_test.drop(columns=to_drop_te)

    print(f'[Step 8] 删除冗余特征: {to_drop_tr}  剩余: {X_train.shape[1]} 列')
    return X_train, X_test, to_drop_tr


# ─────────────────────────────────────────────
# Step ⑨：缺失值插补
# ─────────────────────────────────────────────
def impute_missing(X_train: pd.DataFrame, X_test: pd.DataFrame,
                   strategy: str = 'median'
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    用指定策略对剩余缺失值进行填充。
    - 'median'：中位数填充（推荐，对极度右偏的计数器特征鲁棒）
    - 'mean'  ：均值填充（计数器特征有极值时会被拉偏）
    - 'zero'  ：0 填充（缺失代表「从未发生」时适用）

    关键：fill_values 仅 fit 于训练集，避免测试集数据泄漏到填充值计算中。

    返回：(X_train_filled, X_test_filled, fill_values_series)
    """
    valid_strategies = {'median', 'mean', 'zero'}
    if strategy not in valid_strategies:
        raise ValueError(f'impute_strategy 必须为 {valid_strategies}，当前: {strategy}')

    if strategy == 'median':
        fill_values = X_train.median()
    elif strategy == 'mean':
        fill_values = X_train.mean()
    else:  # zero
        fill_values = pd.Series(0.0, index=X_train.columns)

    before_tr = X_train.isnull().sum().sum()
    before_te = X_test.isnull().sum().sum()

    X_train = X_train.fillna(fill_values)
    X_test  = X_test.fillna(fill_values)

    after_tr = X_train.isnull().sum().sum()
    after_te = X_test.isnull().sum().sum()

    print(f'[Step 9] 缺失值插补（strategy={strategy}）:')
    print(f'  训练集: {before_tr} → {after_tr} 缺失单元格')
    print(f'  测试集: {before_te} → {after_te} 缺失单元格')
    return X_train, X_test, fill_values


# ─────────────────────────────────────────────
# Step ⑩：log1p 变换（可选，仅用于线性/MLP 模型）
# ─────────────────────────────────────────────
def log_transform_features(X_train: pd.DataFrame,
                            X_test: pd.DataFrame,
                            skew_threshold: float = 5.0
                            ) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    对训练集中偏度 > skew_threshold 的数值特征（非缺失指示变量）应用 log1p 变换。
    仅适用于线性/距离类模型（逻辑回归、SVM、MLP），树模型无需此步骤。

    注意：
    - 缺失指示变量列（_missing 后缀）不做变换
    - 直方图聚合列（_sum/_argmax/_entropy）中 sum 列可选变换，argmax/entropy 不变换
    - 插补后再做变换（无 NaN）

    返回：(X_train_log, X_test_log, log_cols)
    """
    # 不做变换的列：缺失指示变量、argmax（整数索引）、entropy（已在 [0,1]）
    skip_suffix = ('_missing', '_argmax', '_entropy')
    candidate_cols = [c for c in X_train.columns
                      if not any(c.endswith(s) for s in skip_suffix)]

    skewness = X_train[candidate_cols].skew()
    log_cols = skewness[skewness > skew_threshold].index.tolist()

    X_train = X_train.copy()
    X_test  = X_test.copy()

    # log1p 仅对非负值有意义，先 clip 到 0
    for col in log_cols:
        X_train[col] = np.log1p(X_train[col].clip(lower=0))
        X_test[col]  = np.log1p(X_test[col].clip(lower=0))

    print(f'[Step 10] log1p 变换（偏度 > {skew_threshold}）: {len(log_cols)} 列')
    return X_train, X_test, log_cols


# ─────────────────────────────────────────────
# Step ⑪：分层划分验证集
# ─────────────────────────────────────────────
def stratified_val_split(X_train: pd.DataFrame, y_train: pd.Series,
                          val_size: float = 0.2,
                          random_state: int = 42
                          ) -> tuple:
    """
    从训练集中切分出验证集（Stratified Split）。
    使用分层采样（Stratified）确保正类（pos）在训练/验证集中比例一致。
    注意：官方测试集（aps_failure_test_set.csv）已预先划分，直接作为 hold-out 测试集。

    返回：(X_tr, X_val, y_tr, y_val)
    """
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size,
                                 random_state=random_state)
    tr_idx, val_idx = next(sss.split(X_train, y_train))

    X_tr  = X_train.iloc[tr_idx].reset_index(drop=True)
    X_val = X_train.iloc[val_idx].reset_index(drop=True)
    y_tr  = y_train.iloc[tr_idx].reset_index(drop=True)
    y_val = y_train.iloc[val_idx].reset_index(drop=True)

    print(f'[Step 11] 分层切分验证集（val_size={val_size}）:')
    print(f'  训练子集: {len(X_tr)}  (pos={y_tr.sum()}, neg={(y_tr==0).sum()})')
    print(f'  验证集:   {len(X_val)}  (pos={y_val.sum()}, neg={(y_val==0).sum()})')
    return X_tr, X_val, y_tr, y_val


# ─────────────────────────────────────────────
# Step ⑫：不平衡处理（可选，仅作用于训练子集）
# ─────────────────────────────────────────────
def handle_imbalance(X_tr: pd.DataFrame, y_tr: pd.Series,
                     strategy: str = 'none',
                     random_state: int = 42
                     ) -> tuple[pd.DataFrame, pd.Series]:
    """
    处理极度类别不平衡（不平衡比 ≈ 59:1）。

    策略说明（优先使用模型内置方法，该步骤作为额外补充）：
      'none'       : 不做采样，依赖模型的 class_weight='balanced' 或 scale_pos_weight=59
      'smote'      : SMOTE 过采样（合成少数类样本，需 pip install imbalanced-learn）
      'undersample': 随机欠采样多数类（快速但丢失信息）
      'hybrid'     : SMOTE + 欠采样组合（imblearn 的 SMOTETomek）

    注意：仅对训练子集操作，验证集/测试集保持原始分布！
    """
    if strategy == 'none':
        print(f'[Step 12] 不平衡处理: 跳过（策略=none）')
        print(f'          建议：XGBoost 设 scale_pos_weight=59，其他树模型设 class_weight="balanced"')
        return X_tr, y_tr

    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.combine import SMOTETomek
    except ImportError:
        print('[Step 12] 警告：imbalanced-learn 未安装，跳过采样（pip install imbalanced-learn）')
        return X_tr, y_tr

    before_pos = y_tr.sum()
    before_neg = (y_tr == 0).sum()

    if strategy == 'smote':
        # SMOTE：在少数类（pos）周围合成新样本
        # k_neighbors=5（默认），合成后 pos 数量与 neg 相同
        sampler = SMOTE(random_state=random_state)
    elif strategy == 'undersample':
        # 随机欠采样多数类（neg）到与少数类（pos）相同数量
        sampler = RandomUnderSampler(random_state=random_state)
    elif strategy == 'hybrid':
        # SMOTETomek：SMOTE 过采样 + Tomek Links 清理边界噪声
        sampler = SMOTETomek(random_state=random_state, n_jobs=-1)
    else:
        raise ValueError(f'未知 imbalance_strategy: {strategy}。'
                         f'可选: none / smote / undersample / hybrid')

    X_resampled, y_resampled = sampler.fit_resample(X_tr, y_tr)
    X_tr = pd.DataFrame(X_resampled, columns=X_tr.columns)
    y_tr = pd.Series(y_resampled, name=y_tr.name)

    print(f'[Step 12] 不平衡处理（strategy={strategy}）:')
    print(f'  采样前: pos={before_pos}, neg={before_neg}')
    print(f'  采样后: pos={y_tr.sum()}, neg={(y_tr==0).sum()}')
    return X_tr, y_tr


# ─────────────────────────────────────────────
# Step ⑬：特征缩放（可选，线性/MLP 模型需要）
# ─────────────────────────────────────────────
def scale_features(X_tr: pd.DataFrame, X_val: pd.DataFrame,
                   X_test: pd.DataFrame, method: str = 'none'
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
    """
    对特征进行缩放（仅 fit 于训练子集，同步变换验证集和测试集）。

    'none'    : 不缩放（推荐树模型，XGBoost/LightGBM/RF 不需要缩放）
    'robust'  : RobustScaler（基于 IQR，对计数器特征的极值鲁棒）
    'standard': StandardScaler（标准化，对线性模型标准选项）

    注意：缺失指示变量列（0/1 二元）不应被缩放 → 训练前将其临时分离再合并。
    """
    if method == 'none':
        print('[Step 13] 特征缩放: 跳过（strategy=none）')
        return X_tr, X_val, X_test, None

    # 区分需要缩放的列（连续特征）和不需要缩放的列（二元指示变量）
    no_scale_cols = [c for c in X_tr.columns if c.endswith('_missing')]
    scale_cols    = [c for c in X_tr.columns if c not in no_scale_cols]

    if method == 'robust':
        scaler = RobustScaler()
    elif method == 'standard':
        scaler = StandardScaler()
    else:
        raise ValueError(f'未知 scale_method: {method}。可选: none / robust / standard')

    # fit 仅在训练子集上
    X_tr_scaled   = scaler.fit_transform(X_tr[scale_cols])
    X_val_scaled  = scaler.transform(X_val[scale_cols])
    X_test_scaled = scaler.transform(X_test[scale_cols])

    def _reassemble(X_orig, scaled_arr):
        df_scaled = pd.DataFrame(scaled_arr, columns=scale_cols, index=X_orig.index)
        return pd.concat([df_scaled, X_orig[no_scale_cols].reset_index(drop=True)], axis=1)

    X_tr   = _reassemble(X_tr,   X_tr_scaled)
    X_val  = _reassemble(X_val,  X_val_scaled)
    X_test = _reassemble(X_test, X_test_scaled)

    print(f'[Step 13] 特征缩放（method={method}）: {len(scale_cols)} 列已缩放，'
          f'{len(no_scale_cols)} 列（指示变量）跳过')
    return X_tr, X_val, X_test, scaler


# ─────────────────────────────────────────────
# Step ⑭：保存处理后数据
# ─────────────────────────────────────────────
def save_processed(X_tr, X_val, X_test, y_tr, y_val, y_test,
                   fill_values, scaler,
                   dropped_high_miss, dropped_redundant,
                   indicator_cols, agg_cols, log_cols,
                   config: dict):
    """
    将处理后的训练/验证/测试集保存为 CSV，并保存元信息 JSON。
    """
    splits = [
        ('train', X_tr,   y_tr),
        ('val',   X_val,  y_val),
        ('test',  X_test, y_test),
    ]
    for name, X, y in splits:
        out = X.copy()
        out[TARGET_COL] = y.values
        path = os.path.join(OUTPUT_DIR, f'{name}.csv')
        out.to_csv(path, index=False)
        pos_cnt = int(y.sum())
        neg_cnt = int((y == 0).sum())
        print(f'[保存] {name}.csv  shape={out.shape}  pos={pos_cnt}, neg={neg_cnt}  → {path}')

    # 元信息
    meta = {
        'features':              X_tr.columns.tolist(),
        'n_features':            X_tr.shape[1],
        'n_train':               len(X_tr),
        'n_val':                 len(X_val),
        'n_test':                len(X_test),
        'target':                TARGET_COL,
        'label_map':             {'neg': 0, 'pos': 1},
        'cost_fp':               COST_FP,
        'cost_fn':               COST_FN,
        'scaler':                scaler.__class__.__name__ if scaler else 'None',
        'dropped_high_missing':  dropped_high_miss,
        'dropped_redundant':     dropped_redundant,
        'missing_indicator_cols':indicator_cols,
        'hist_aggregate_cols':   agg_cols,
        'log_transformed_cols':  log_cols,
        'fill_values_sample':    fill_values.head(20).to_dict(),  # 仅保存前 20 个
        'class_dist_train': {
            'pos': int(y_tr.sum()),
            'neg': int((y_tr == 0).sum()),
        },
        'config': config,
    }
    meta_path = os.path.join(OUTPUT_DIR, 'preprocess_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f'[保存] 元信息 → {meta_path}')


# ─────────────────────────────────────────────
# 代价评估工具函数
# ─────────────────────────────────────────────
def total_cost(y_true, y_pred_binary,
               cost_fp: int = COST_FP,
               cost_fn: int = COST_FN) -> tuple:
    """
    计算 Scania APS 官方评估代价。

    参数：
        y_true / y_pred_binary: 数组，0=neg，1=pos
    返回：
        (total_cost, fp_count, fn_count, tp_count, tn_count)
    """
    cm = confusion_matrix(y_true, y_pred_binary, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    cost = cost_fp * fp + cost_fn * fn
    return int(cost), int(fp), int(fn), int(tp), int(tn)


def threshold_cost_curve(y_true, y_prob,
                         cost_fp: int = COST_FP,
                         cost_fn: int = COST_FN,
                         thresholds=None) -> pd.DataFrame:
    """
    在不同决策阈值下计算代价，用于寻找最优阈值。

    由于 FN 代价（500）远大于 FP 代价（10），最优阈值通常远低于 0.5。
    IDA 竞赛 Top-3 方案对应的 FN 数量：9 / 12 / 15（测试集 16,000 样本）。

    返回 DataFrame，列：threshold / total_cost / fp / fn / tp / recall / precision
    """
    if thresholds is None:
        thresholds = np.linspace(0.005, 0.995, 500)

    records = []
    for t in thresholds:
        pred = (np.asarray(y_prob) >= t).astype(int)
        cost, fp, fn, tp, tn = total_cost(y_true, pred, cost_fp, cost_fn)
        recall    = tp / (tp + fn + 1e-9)
        precision = tp / (tp + fp + 1e-9)
        records.append({
            'threshold':  round(float(t), 4),
            'total_cost': cost,
            'fp': fp, 'fn': fn, 'tp': tp, 'tn': tn,
            'recall':     round(recall,    4),
            'precision':  round(precision, 4),
        })
    return pd.DataFrame(records)


def find_optimal_threshold(y_true, y_prob,
                           cost_fp: int = COST_FP,
                           cost_fn: int = COST_FN,
                           verbose: bool = True) -> float:
    """
    在验证集上搜索使 Total_Cost 最小的决策阈值。

    使用方法：
        optimal_t = find_optimal_threshold(y_val, y_prob_val)
        y_pred = (y_prob_test >= optimal_t).astype(int)
        cost, fp, fn, *_ = total_cost(y_test, y_pred)
    """
    curve = threshold_cost_curve(y_true, y_prob, cost_fp, cost_fn)
    best  = curve.loc[curve['total_cost'].idxmin()]

    if verbose:
        print(f'最优阈值:     {best["threshold"]:.4f}')
        print(f'最低 Total_Cost: {best["total_cost"]:.0f}')
        print(f'  FP={best["fp"]:.0f},  FN={best["fn"]:.0f},  '
              f'Recall={best["recall"]:.4f},  Precision={best["precision"]:.4f}')
    return float(best['threshold'])


# ─────────────────────────────────────────────
# 单样本推断工具（训练后使用）
# ─────────────────────────────────────────────
def predict_single(row: dict,
                   feature_cols: list,
                   fill_values: pd.Series,
                   clf,
                   threshold: float = 0.5,
                   scaler=None) -> dict:
    """
    对单条样本（字典格式）进行推断，返回预测结果和代价信息。

    参数：
        row          : 原始特征字典（可含 'na' 字符串或缺失 key）
        feature_cols : 预处理后的特征列名列表（meta['features']）
        fill_values  : 插补填充值（meta 中的 fill_values 或 NumpyEncoder 反序列化后的结果）
        clf          : 训练好的分类器（需有 predict_proba 方法）
        threshold    : 决策阈值（由 find_optimal_threshold 在验证集上确定）
        scaler       : 特征缩放器（None 表示不缩放，对应树模型）
    返回：
        {
          'prediction' : 0（neg）或 1（pos，APS 故障）,
          'probability': pos 类的预测概率,
          'threshold'  : 使用的决策阈值,
          'alert'      : True 表示需要送修检查,
        }
    """
    # 替换字符串 'na' 为 NaN
    clean_row = {k: (np.nan if str(v).strip().lower() == 'na' else v)
                 for k, v in row.items()}

    # 构建 DataFrame（只保留模型需要的特征，缺失的特征用 fill_values 补充）
    row_df = pd.DataFrame([clean_row])

    # 添加缺失指示变量（在插补前生成）
    for col in feature_cols:
        if col.endswith('_missing'):
            src = col.replace('_missing', '')
            row_df[col] = 1 if (src not in row_df.columns or
                                pd.isna(row_df.get(src, pd.Series([np.nan])).iloc[0])) else 0

    # Sentinel 替换
    for col in row_df.columns:
        if col in row_df.columns and not col.endswith('_missing'):
            val = row_df[col].iloc[0]
            if pd.notna(val) and val > SENTINEL_THRESHOLD:
                row_df[col] = np.nan

    # 直方图聚合特征
    for group_name, bin_cols in HIST_GROUPS.items():
        exist_bins = [c for c in bin_cols if c in row_df.columns]
        if not exist_bins:
            continue
        vals = row_df[exist_bins].fillna(0).values[0]
        row_df[f'{group_name}_sum']    = vals.sum()
        row_df[f'{group_name}_argmax'] = int(vals.argmax())
        total = vals.sum()
        if total > 0:
            prob = vals / total
            ent  = -(prob * np.log2(prob + 1e-12)).sum()
            row_df[f'{group_name}_entropy'] = ent / np.log2(len(vals))
        else:
            row_df[f'{group_name}_entropy'] = 0.0

    # 保证列顺序与训练时一致，补充缺失列
    for col in feature_cols:
        if col not in row_df.columns:
            row_df[col] = np.nan
    row_df = row_df[feature_cols]

    # 插补填充值
    row_df = row_df.fillna(fill_values)

    # 缩放（可选）
    if scaler is not None:
        no_scale_cols = [c for c in feature_cols if c.endswith('_missing')]
        scale_cols    = [c for c in feature_cols if c not in no_scale_cols]
        row_df[scale_cols] = scaler.transform(row_df[scale_cols])

    # 预测
    prob_pos    = clf.predict_proba(row_df)[0, 1]
    prediction  = int(prob_pos >= threshold)

    return {
        'prediction':  prediction,
        'probability': round(float(prob_pos), 6),
        'threshold':   threshold,
        'alert':       bool(prediction == 1),
        'label':       'pos（APS故障，建议立即送修）' if prediction == 1 else 'neg（非APS故障）',
    }


# ─────────────────────────────────────────────
# 主流程：run_preprocessing
# ─────────────────────────────────────────────
def run_preprocessing(
    sentinel_threshold:          float = SENTINEL_THRESHOLD,   # Sentinel 阈值
    drop_missing_threshold:      float = HIGH_MISSING_DROP_THRESHOLD,  # 高缺失删除阈值
    missing_indicator_threshold: float = MISSING_INDICATOR_THRESHOLD,  # 指示变量阈值
    add_hist_aggregates:         bool  = True,    # 是否添加直方图聚合特征
    drop_redundant:              bool  = True,    # 是否删除冗余特征（cq_000/bv_000）
    impute_strategy:             str   = 'median', # 插补策略：'median'|'mean'|'zero'
    log_transform:               bool  = False,   # 是否 log1p 变换（线性/MLP 模型时设 True）
    log_skew_threshold:          float = 5.0,     # log1p 的偏度阈值
    val_size:                    float = 0.20,    # 验证集比例（从训练集切分）
    imbalance_strategy:          str   = 'none',  # 不平衡策略：'none'|'smote'|'undersample'|'hybrid'
    scale_method:                str   = 'none',  # 缩放：'none'|'robust'|'standard'
    random_state:                int   = 42,
) -> tuple:
    """
    完整预处理流水线（14 步）。

    ┌───────────────────────────────────────────────────────────┐
    │  推荐配置速查                                              │
    ├──────────────────────┬────────────────────────────────────┤
    │ 树模型（XGB/LGB/RF） │ log_transform=False, scale='none'  │
    │                      │ imbalance='none'（用 class_weight） │
    ├──────────────────────┼────────────────────────────────────┤
    │ 逻辑回归 / MLP       │ log_transform=True, scale='robust' │
    │                      │ imbalance='smote'                  │
    └──────────────────────┴────────────────────────────────────┘

    返回：(X_tr, X_val, X_test, y_tr, y_val, y_test, scaler, fill_values)
        - X_tr, X_val, X_test: pd.DataFrame（特征，已预处理）
        - y_tr, y_val, y_test: pd.Series（标签，0=neg, 1=pos）
        - scaler: 缩放器对象（'none' 时为 None）
        - fill_values: pd.Series（插补填充值，推断时需要）
    """
    print('=' * 60)
    print('Scania APS 数据预处理流水线（14 步）')
    print('=' * 60)

    config = dict(
        sentinel_threshold=sentinel_threshold,
        drop_missing_threshold=drop_missing_threshold,
        missing_indicator_threshold=missing_indicator_threshold,
        add_hist_aggregates=add_hist_aggregates,
        drop_redundant=drop_redundant,
        impute_strategy=impute_strategy,
        log_transform=log_transform,
        log_skew_threshold=log_skew_threshold,
        val_size=val_size,
        imbalance_strategy=imbalance_strategy,
        scale_method=scale_method,
        random_state=random_state,
    )

    # ① 加载
    train_raw, test_raw = load_data()

    # ② 标签编码
    X_train, y_train = encode_label(train_raw)
    X_test,  y_test  = encode_label(test_raw)

    # ③ 删除训练集重复行
    X_train, y_train = drop_duplicates(X_train, y_train, name='train')

    # ④ 替换 Sentinel 值
    X_train = replace_sentinel(X_train, sentinel_threshold)
    X_test  = replace_sentinel(X_test,  sentinel_threshold)

    # ⑤ 删除高缺失率特征（fit on train）
    X_train, X_test, dropped_high_miss = drop_high_missing(
        X_train, X_test, drop_missing_threshold)

    # ⑥ 添加缺失指示变量（fit on train 的缺失率）
    X_train, X_test, indicator_cols = add_missing_indicators(
        X_train, X_test, missing_indicator_threshold)

    # ⑦ 直方图聚合特征（可选）
    if add_hist_aggregates:
        X_train, X_test, agg_cols = add_histogram_aggregates(X_train, X_test)
    else:
        agg_cols = []
        print('[Step 7] 直方图聚合特征: 跳过')

    # ⑧ 删除冗余特征（可选）
    if drop_redundant:
        X_train, X_test, dropped_redundant = drop_redundant_features(X_train, X_test)
    else:
        dropped_redundant = []
        print('[Step 8] 删除冗余特征: 跳过')

    # ⑨ 缺失值插补（fit on train）
    X_train, X_test, fill_values = impute_missing(X_train, X_test, impute_strategy)

    # ⑩ log1p 变换（可选，线性/MLP 模型）
    if log_transform:
        X_train, X_test, log_cols = log_transform_features(
            X_train, X_test, log_skew_threshold)
    else:
        log_cols = []
        print('[Step 10] log1p 变换: 跳过（tree 模型无需）')

    # ⑪ 分层切分验证集（从训练集中划分）
    X_tr, X_val, y_tr, y_val = stratified_val_split(
        X_train, y_train, val_size, random_state)

    # ⑫ 不平衡处理（仅作用于训练子集 X_tr/y_tr）
    X_tr, y_tr = handle_imbalance(X_tr, y_tr, imbalance_strategy, random_state)

    # ⑬ 特征缩放（fit on X_tr，同步 transform X_val / X_test）
    X_tr, X_val, X_test, scaler = scale_features(
        X_tr, X_val, X_test, scale_method)

    # ⑭ 保存
    print('\n[Step 14] 保存处理结果...')
    save_processed(
        X_tr, X_val, X_test, y_tr, y_val, y_test,
        fill_values, scaler,
        dropped_high_miss, dropped_redundant,
        indicator_cols, agg_cols, log_cols,
        config,
    )

    print('\n' + '=' * 60)
    print(f'预处理完成  最终特征维度: {X_tr.shape[1]}')
    print(f'训练子集: {X_tr.shape}   验证集: {X_val.shape}   测试集: {X_test.shape}')
    print(f'输出目录: {OUTPUT_DIR}')
    print('=' * 60)

    return X_tr, X_val, X_test, y_tr, y_val, y_test, scaler, fill_values


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # ── 树模型推荐配置（XGBoost / LightGBM / RandomForest）──
    tree_cfg = dict(
        sentinel_threshold=2e9,
        drop_missing_threshold=0.80,
        missing_indicator_threshold=0.05,
        add_hist_aggregates=True,
        drop_redundant=True,
        impute_strategy='median',
        log_transform=False,          # 树模型无需 log1p
        val_size=0.20,
        imbalance_strategy='none',    # 依赖 scale_pos_weight=59 / class_weight='balanced'
        scale_method='none',          # 树模型无需缩放
    )

    # ── 线性/MLP 模型配置（LogisticRegression / MLP）──
    # linear_cfg = dict(
    #     sentinel_threshold=2e9,
    #     drop_missing_threshold=0.80,
    #     missing_indicator_threshold=0.05,
    #     add_hist_aggregates=True,
    #     drop_redundant=True,
    #     impute_strategy='median',
    #     log_transform=True,           # 线性模型需要 log1p
    #     log_skew_threshold=5.0,
    #     val_size=0.20,
    #     imbalance_strategy='smote',   # 线性模型 class_weight 效果不如采样
    #     scale_method='robust',        # RobustScaler 对极值鲁棒
    # )

    X_tr, X_val, X_test, y_tr, y_val, y_test, scaler, fill_values = \
        run_preprocessing(**tree_cfg)

    # ── 代价基准示例 ──
    print('\n=== 代价基准（随机预测示例，仅供参考）===')
    dummy_pred = np.zeros(len(y_test), dtype=int)          # 全预测 neg
    cost, fp, fn, tp, tn = total_cost(y_test, dummy_pred)
    print(f'  全预测 neg: Total_Cost={cost:,}  FP={fp}, FN={fn}')

    dummy_pred_pos = np.ones(len(y_test), dtype=int)       # 全预测 pos
    cost2, fp2, fn2, *_ = total_cost(y_test, dummy_pred_pos)
    print(f'  全预测 pos: Total_Cost={cost2:,}  FP={fp2}, FN={fn2}')
    print(f'  IDA Top-1 基准: Total_Cost=9,920  FP=542, FN=9')
