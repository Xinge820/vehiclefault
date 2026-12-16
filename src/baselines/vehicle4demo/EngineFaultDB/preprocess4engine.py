"""
EngineFaultDB 数据预处理脚本
================================
数据集背景：
    基于 C14NE 火花点火发动机，在实验室受控环境下采集。
    采集设备：NGA 6000 气体分析仪 + National Instruments USB 6008 数据采集卡。
    目标任务：多分类故障诊断（0=正常, 1=故障1, 2=故障2, 3=故障3）。

特征物理含义（含实测数据范围）：
    MAP              : 进气歧管压力传感器输出电压 (V，0–5V 量程)  均值=1.83, 范围=0.45–4.55
    TPS              : 节气门位置传感器输出电压 (V，0–5V 量程)    均值=1.40, 范围=0.38–4.05
    Force            : 发动机输出扭矩 (N)                        均值=287,  范围=2.6–1537
    Power            : 发动机输出功率 (kW)                       均值=5.7,  范围=0.5–33.9
    RPM              : 发动机转速 (r/min)                        均值=2398, 范围=1066–5013
    Consumption L/H  : 瞬时油耗率 (L/h)                         均值=4.5,  范围=1.9–14.8
    Consumption L/100KM: 百公里油耗 (L/100km)                   均值=8.9,  范围=5.2–20.0
    Speed            : 车速 (km/h) —— 与 RPM 相关系数 r=0.997   均值=51.7, 范围=22.8–107.5
    CO               : 排放 CO 浓度 (%)  —— 最强故障判别特征      均值=1.93, 范围=0.42–10.13
    HC               : 未燃碳氢化合物 (ppm) —— KW-H 值最高       均值=188,  范围=1.8–975.7
    CO2              : 排放 CO2 浓度 (%)                         均值=13.0, 范围=8.6–15.1
    O2               : 排放 O2 浓度 (%)                         均值=0.59, 范围=0.20–1.15
    Lambda           : 过量空气系数 (无量纲) —— =1 化学计量       均值=0.964, 范围=0.695–1.149
    AFR              : 空燃比 (无量纲) —— AFR = Lambda×14.7，r=1.0  均值=14.2, 范围=10.2–16.9

故障类别（实测）：
    0 = Normal  16,000 条 (28.57%)
    1 = Fault-1 10,998 条 (19.64%)  —— CO↑(3.17%)、HC↑(260ppm)、λ↓(0.930) → 混合气过浓/不完全燃烧
    2 = Fault-2 15,000 条 (26.79%)  —— RPM↑、Force↑，燃烧接近化学计量
    3 = Fault-3 14,001 条 (25.00%)  —— 与 Fault-2 相近，Force/Power 分布略有差异
    不平衡比 = 1.45（轻度），优先使用 class_weight='balanced'

数据分析关键结论（来自 dataset_anaylsis.ipynb）：
    1. Lambda↔AFR r=1.000：数学等价，删除 AFR
    2. RPM↔Speed  r=0.997：实验室固定档位，Speed 完全冗余，删除
    3. CO/HC 的统计异常值（IQR 方法下 10.7%/8.9%）是 Fault-1 的真实故障信号，禁止截断
    4. Force/Power 异常率高（19.6%/20.7%）源于多工况分布，禁止截断
    5. HC(skew=4.87)、CO(skew=2.09)、Power(skew=1.67)、Force(skew=1.52) 需 log1p 变换
    6. MAP/TPS 为传感器电压，实测范围 0.3–5V，非 kPa/百分比
    7. PCA 显示 4 个主成分可解释 90% 方差，类别线性不可分 → 推荐树模型/MLP
"""

import os
import json
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """将 numpy 数值类型转换为 Python 原生类型，避免 JSON 序列化报错。"""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.feature_selection import mutual_info_classif
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 0. 路径与常量配置
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, '..', 'dataset', 'EngineFaultDB_Final', 'EngineFaultDB_Final.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'processed')
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_COL = 'Fault'

# 特征按物理域分组
FEATURE_GROUPS = {
    '发动机工况':  ['MAP', 'TPS', 'RPM', 'Speed'],
    '机械输出':    ['Force', 'Power'],
    '燃油经济性':  ['Consumption L/H', 'Consumption L/100KM'],
    '尾气排放':    ['CO', 'HC', 'CO2', 'O2'],
    '燃烧质量':    ['Lambda', 'AFR'],
}
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

# 分析确认：这些特征的"统计异常值"是真实故障信号或多工况数据，不做 Winsorization
# CO/HC：Fault-1 故障特征；Force/Power：高负荷工况点
NO_WINSORIZE = {'CO', 'HC', 'Force', 'Power'}

# 需要 log1p 变换的偏态特征（skew > 1.5，对线性/神经网络模型有帮助）
LOG_TRANSFORM_FEATURES = ['CO', 'HC', 'Force', 'Power']


# ─────────────────────────────────────────────
# 1. 数据加载与基础校验
# ─────────────────────────────────────────────
def load_and_validate(path: str) -> pd.DataFrame:
    """
    加载 CSV 并执行完整性校验：
      - 列名完整性
      - Fault 列仅含 {0, 1, 2, 3}
      - 所有特征列可转为数值类型
    实测结果：55,999 行 × 15 列，无缺失，无非法标签。
    """
    df = pd.read_csv(path)
    print(f"[加载] 原始数据维度: {df.shape}")

    missing_cols = set([TARGET_COL] + ALL_FEATURES) - set(df.columns)
    if missing_cols:
        raise ValueError(f"列缺失: {missing_cols}")

    invalid_mask = ~df[TARGET_COL].isin({0, 1, 2, 3})
    if invalid_mask.any():
        print(f"[警告] 发现 {invalid_mask.sum()} 条非法 Fault 标签，删除")
        df = df[~invalid_mask].reset_index(drop=True)

    for col in ALL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


# ─────────────────────────────────────────────
# 2. 缺失值处理
# ─────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    实测：本数据集无缺失值（分析确认），此步骤作为防御性保障。
    策略：
      - 缺失率 > 50%：删列（传感器整体失效）
      - 缺失率 ≤ 50%：按 Fault 类别分组填充中位数
        （按类别填充可保留各故障状态的特征模式）
    """
    missing_pct = df[ALL_FEATURES].isnull().mean()

    if missing_pct.sum() == 0:
        print("[缺失值] 无缺失值（已实测确认），跳过")
        return df

    drop_cols = missing_pct[missing_pct > 0.5].index.tolist()
    if drop_cols:
        print(f"[缺失值] 缺失率 >50%，删除: {drop_cols}")
        df = df.drop(columns=drop_cols)

    fill_cols = [c for c in ALL_FEATURES if c in df.columns and df[c].isnull().any()]
    if fill_cols:
        print(f"[缺失值] 按 Fault 分组中位数填充: {fill_cols}")
        df[fill_cols] = df.groupby(TARGET_COL)[fill_cols].transform(
            lambda x: x.fillna(x.median())
        )
        df[fill_cols] = df[fill_cols].fillna(df[fill_cols].median())

    return df


# ─────────────────────────────────────────────
# 3. 重复值处理
# ─────────────────────────────────────────────
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    删除完全重复行。
    实测：1 条完全重复行（占比 0.00%），删除后剩 55,998 条。
    注意：传感器稳态数据中相近但不完全相同的行不视为重复。
    """
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[去重] 删除 {n_before - len(df)} 条完全重复行，剩余 {len(df)} 条")
    return df


# ─────────────────────────────────────────────
# 4. 物理约束校验
# ─────────────────────────────────────────────

# 基于实测数据范围设定的合理物理边界（含适度裕量）
# 关键修正：
#   MAP/TPS  —— 传感器输出电压（V），实测范围 0.45–4.55 / 0.38–4.05，非 kPa/%
#   Force    —— 实测最大 1537N，原边界 500N 错误，修正为 1600N
#   CO       —— Fault-1 故障时可达 10%，上界设为 12% 留裕量
PHYSICAL_BOUNDS = {
    'MAP':                  (0.3,   5.0),    # V，传感器电压，0–5V 量程
    'TPS':                  (0.3,   5.0),    # V，传感器电压，0–5V 量程
    'Force':                (0.0,   1600.0), # N，实测最大 1537N（高负荷工况真实值）
    'Power':                (0.0,   40.0),   # kW，实测最大 33.9kW
    'RPM':                  (500.0, 5500.0), # r/min，实测范围 1066–5013
    'Consumption L/H':      (1.0,   20.0),   # L/h，实测范围 1.9–14.8
    'Consumption L/100KM':  (4.0,   25.0),   # L/100km，实测范围 5.2–20.0
    'Speed':                (15.0,  120.0),  # km/h，实测范围 22.8–107.5
    'CO':                   (0.0,   12.0),   # %，Fault-1 可达 10.13%，上界留裕量
    'HC':                   (0.0,   1100.0), # ppm，实测最大 975.7ppm
    'CO2':                  (7.0,   17.0),   # %，实测范围 8.6–15.1
    'O2':                   (0.0,   2.0),    # %，实测最大 1.15%，O2 无异常值（已确认）
    'Lambda':               (0.6,   1.3),    # 无量纲，实测范围 0.695–1.149
    'AFR':                  (8.0,   20.0),   # 无量纲，实测范围 10.2–16.9
}

def apply_physical_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """
    超出物理边界的值视为传感器记录错误，置为 NaN 后用分组中位数填充。
    注意：CO/HC/Force/Power 的高值已在分析中确认为真实测量值，其物理上界
    已相应调宽，正常运行时不会触发此过滤。
    """
    flagged = []
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        out_mask = (df[col] < lo) | (df[col] > hi)
        n_out = out_mask.sum()
        if n_out > 0:
            flagged.append(f"{col}:{n_out}")
            df.loc[out_mask, col] = np.nan

    if flagged:
        print(f"[物理约束] 超范围值置 NaN: {', '.join(flagged)}")
        need_fill = [c for c in PHYSICAL_BOUNDS if c in df.columns and df[c].isnull().any()]
        df[need_fill] = df.groupby(TARGET_COL)[need_fill].transform(
            lambda x: x.fillna(x.median())
        )
    else:
        print("[物理约束] 所有特征均在合理范围内，无需处理")

    return df


# ─────────────────────────────────────────────
# 5. 统计异常值 Winsorization（选择性）
# ─────────────────────────────────────────────
def winsorize_features(df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
    """
    对部分特征做 Winsorization（截断到边界而非删行）。

    重要：以下特征【跳过】Winsorization（定义在 NO_WINSORIZE 中）：
      - CO、HC  : 高值是 Fault-1 的真实故障特征（IQR 方法下"异常值"率 10.7%/8.9%）
      - Force、Power: 高值对应高负荷工况，属多工况分布的正常部分（19.6%/20.7%）

    仅对剩余特征（MAP、TPS、RPM、Speed、Consumption、CO2、O2、Lambda、AFR）做截断，
    这些特征的 IQR 异常值（5–18%）更可能是传感器毛刺或记录误差。

    method='iqr'   : Q1-1.5×IQR ~ Q3+1.5×IQR（推荐，无正态假设）
    method='zscore': 均值 ± 3σ（要求近似正态）
    """
    features_to_process = [f for f in ALL_FEATURES
                            if f in df.columns and f not in NO_WINSORIZE]

    if method == 'iqr':
        for col in features_to_process:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

    elif method == 'zscore':
        from scipy import stats as sp_stats
        for col in features_to_process:
            mean, std = df[col].mean(), df[col].std()
            df[col] = df[col].clip(lower=mean - 3 * std, upper=mean + 3 * std)

    skipped = sorted(NO_WINSORIZE & set(df.columns))
    print(f"[Winsorize] 方法={method.upper()}，处理 {len(features_to_process)} 个特征")
    print(f"  跳过（保留原始值）: {skipped}")
    return df


# ─────────────────────────────────────────────
# 6. 偏态特征 log1p 变换
# ─────────────────────────────────────────────
def log_transform_skewed(df: pd.DataFrame,
                          apply: bool = True) -> tuple:
    """
    对强右偏特征做 log1p 变换，改善分布对称性。

    实测偏度：HC=4.87、CO=2.09、Power=1.67、Force=1.52（均 > 1.5 阈值）

    物理合理性：
      - CO/HC：浓度值 ≥ 0，log1p 适用，变换后可线性建模
      - Force/Power：功率/扭矩 ≥ 0，log1p 适用

    apply=True  : 做变换（用于线性模型 / 神经网络 / SVM）
    apply=False : 跳过（用于树模型，天然对偏态不敏感）

    返回：(transformed_df, log_transformed_cols)
      log_transformed_cols 用于后续反变换（如需输出原始单位）
    """
    log_cols = []
    if not apply:
        print("[log1p] 跳过偏态变换（适用于树模型）")
        return df, log_cols

    for col in LOG_TRANSFORM_FEATURES:
        if col not in df.columns:
            continue
        # 确保值 ≥ 0（物理量不应为负，物理约束步骤后已保证）
        if (df[col] < 0).any():
            df[col] = df[col].clip(lower=0)
        df[col] = np.log1p(df[col])
        log_cols.append(col)

    print(f"[log1p] 对以下特征做 log1p 变换: {log_cols}")
    print("  注意：后续预测结果若需还原，对这些特征做 np.expm1()")
    return df, log_cols


# ─────────────────────────────────────────────
# 7. 特征工程（领域知识衍生特征）
# ─────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    基于发动机燃烧理论构造衍生特征，增强模型对故障模式的感知能力。

    1. Lambda_deviation = |Lambda - 1.0|
       物理意义：过量空气系数偏离化学计量点的绝对量。
       Fault-1 λ=0.930 → Lambda_deviation=0.070（高于 Normal 的 0.043）。

    2. Combustion_efficiency = CO2 / (CO + CO2 + ε)
       物理意义：碳完全燃烧比例的近似。完全燃烧时 CO→0，CO2 最大，值趋近 1。
       Fault-1 CO 升高 → 燃烧效率显著下降（区分完全/不完全燃烧）。

    3. Power_per_RPM = Power / (RPM + ε)
       物理意义：单位转速下的输出功率，反映发动机机械效率。
       故障引起的机械损耗会使该值下降。

    4. HC_CO_ratio = HC / (CO + ε)
       物理意义：HC/CO 比可辅助区分两类燃烧异常：
         - 混合气过浓：CO↑，HC↑，但 CO 升幅更大 → 比值偏低
         - 失火（misfire）：HC↑↑，CO 不明显升高 → 比值偏高
       有助于进一步细分故障机理。

    注意：Speed 将在冗余删除步骤中被移除（RPM↔Speed r=0.997），
         因此不再构造基于 Speed 的衍生特征。
    """
    df = df.copy()

    if 'Lambda' in df.columns:
        df['Lambda_deviation'] = (df['Lambda'] - 1.0).abs()

    if 'CO' in df.columns and 'CO2' in df.columns:
        df['Combustion_efficiency'] = df['CO2'] / (df['CO'] + df['CO2'] + 1e-6)

    if 'Power' in df.columns and 'RPM' in df.columns:
        df['Power_per_RPM'] = df['Power'] / (df['RPM'] + 1e-6)

    if 'HC' in df.columns and 'CO' in df.columns:
        df['HC_CO_ratio'] = df['HC'] / (df['CO'] + 1e-6)

    new_feats = ['Lambda_deviation', 'Combustion_efficiency', 'Power_per_RPM', 'HC_CO_ratio']
    added = [f for f in new_feats if f in df.columns]
    print(f"[特征工程] 新增衍生特征: {added}")
    return df


# ─────────────────────────────────────────────
# 8. 冗余特征删除
# ─────────────────────────────────────────────
def drop_redundant_features(df: pd.DataFrame,
                             corr_threshold: float = 0.98) -> pd.DataFrame:
    """
    删除高度线性相关的冗余特征，基于实测相关矩阵结果。

    业务规则删除（优先级最高）：
      ① AFR    : AFR = Lambda × 14.7，Pearson r = 1.000（数学等价，保留 Lambda）
      ② Speed  : RPM↔Speed r = 0.9969（实验室固定档位，Speed 携带零增量信息，保留 RPM）

    动态检测删除：
      扫描上三角相关矩阵，|r| ≥ corr_threshold 的列对，删除后出现的那列
      （保留矩阵中先出现、物理意义更基础的那列）。

    注意：MAP↔TPS(0.884)、TPS↔Force(0.892)、MAP↔Force(0.880) 保留，
          它们在树模型中不会引起问题，且各自携带不同物理语义。
    """
    feat_cols = [c for c in df.columns if c != TARGET_COL]

    # 优先按业务规则删除已知冗余
    priority_drops = []
    if 'AFR' in feat_cols and 'Lambda' in feat_cols:
        priority_drops.append('AFR')
    if 'Speed' in feat_cols and 'RPM' in feat_cols:
        priority_drops.append('Speed')

    df = df.drop(columns=priority_drops, errors='ignore')
    print(f"[冗余删除] 业务规则删除: {priority_drops}  (AFR=Lambda×14.7, Speed≡RPM×k)")

    # 动态检测剩余高相关对
    feat_cols = [c for c in df.columns if c != TARGET_COL]
    corr_mat = df[feat_cols].corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    dynamic_drops = [col for col in upper.columns if (upper[col] >= corr_threshold).any()]
    if dynamic_drops:
        print(f"[冗余删除] 动态检测删除（|r| ≥ {corr_threshold}）: {dynamic_drops}")
        df = df.drop(columns=dynamic_drops, errors='ignore')
    else:
        print(f"[冗余删除] 动态检测：无额外高相关对（阈值 {corr_threshold}）")

    remaining = [c for c in df.columns if c != TARGET_COL]
    print(f"[冗余删除] 剩余特征数: {len(remaining)}")
    return df


# ─────────────────────────────────────────────
# 9. 数据集切分
# ─────────────────────────────────────────────
def split_dataset(df: pd.DataFrame,
                  val_ratio:    float = 0.10,
                  test_ratio:   float = 0.10,
                  random_state: int   = 42) -> tuple:
    """
    分层抽样切分 train / val / test（比例 80 / 10 / 10）。

    stratify=Fault 确保每个子集中各类别比例与原始数据一致，
    对不平衡比 1.45 的轻度不平衡数据集尤为重要。
    切分必须在重采样之前完成，防止测试集数据信息泄露至训练集。
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio / (1 - test_ratio),
        stratify=y_temp, random_state=random_state
    )

    print(f"\n[切分] Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    for name, y_s in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        print(f"  {name} 分布: {dict(y_s.value_counts().sort_index())}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# 10. 特征选择（可选）
# ─────────────────────────────────────────────
def select_features(X_train: pd.DataFrame,
                    y_train: pd.Series,
                    method:  str = 'all',
                    top_k:   int = 10) -> list:
    """
    特征选择，返回保留的特征列名。

    method='all'         : 保留全部（树模型推荐，内置特征选择机制）
    method='mutual_info' : 互信息排序取 top_k，适合线性/神经网络模型
                           不依赖线性假设，对非线性关系敏感。
                           注意：log1p 变换后互信息评估更准确。

    实测 RF 重要性参考（仅供参考，互信息结果可能略有差异）：
      CO(0.127) > Force(0.102) > L/100KM(0.088) > L/H(0.085) > HC(0.083)
      > Power(0.082) > O2(0.073) > RPM(0.068) > CO2(0.066) > TPS(0.048)
      > MAP(0.044) > Lambda(0.029)
    """
    if method == 'all':
        print(f"[特征选择] 保留全部 {len(X_train.columns)} 个特征")
        return X_train.columns.tolist()

    mi = mutual_info_classif(X_train, y_train, random_state=42)
    mi_series = pd.Series(mi, index=X_train.columns).sort_values(ascending=False)
    selected = mi_series.head(top_k).index.tolist()
    print(f"[特征选择] 互信息 Top-{top_k}: {selected}")
    return selected


# ─────────────────────────────────────────────
# 11. 特征缩放
# ─────────────────────────────────────────────
def scale_features(X_train: pd.DataFrame,
                   X_val:   pd.DataFrame,
                   X_test:  pd.DataFrame,
                   method:  str = 'robust') -> tuple:
    """
    特征缩放（仅在训练集 fit，避免数据泄露）。

    method='robust'  : RobustScaler（中位数 + IQR 缩放）
                       推荐：即使 CO、HC、Force 存在大值，中位数缩放不受影响。
    method='standard': StandardScaler（均值 + 标准差）
                       仅在 log1p 变换后使用效果较好。
    method='none'    : 跳过（树模型不需要缩放）。

    量纲差异提示：
      CO（%，均值1.93）vs HC（ppm，均值188）—— 不缩放则 HC 主导距离计算，
      SVM/MLP/KNN 等距离相关模型必须缩放。
    """
    if method == 'none':
        print("[缩放] 跳过（适用于 RF/XGBoost/LightGBM）")
        return X_train, X_val, X_test, None

    scaler = RobustScaler() if method == 'robust' else StandardScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_vl = pd.DataFrame(scaler.transform(X_val),       columns=X_val.columns,   index=X_val.index)
    X_te = pd.DataFrame(scaler.transform(X_test),      columns=X_test.columns,  index=X_test.index)

    print(f"[缩放] 使用 {'RobustScaler' if method == 'robust' else 'StandardScaler'}")
    return X_tr, X_vl, X_te, scaler


# ─────────────────────────────────────────────
# 12. 类别不平衡处理
# ─────────────────────────────────────────────
def handle_class_imbalance(X_train: pd.DataFrame,
                            y_train: pd.Series,
                            strategy: str = 'none') -> tuple:
    """
    类别不平衡处理（仅作用于训练集）。

    实测：不平衡比 1.45（Normal 16,000 vs Fault-1 10,998），属轻度不平衡。
    推荐优先 strategy='none'，在模型层面设置 class_weight='balanced'。

    strategy='none'       : 不重采样，依赖 class_weight（轻度不平衡首选）
    strategy='smote'      : SMOTE 过采样 Fault-1（合成邻近样本）
    strategy='undersample': 欠采样多数类（适合数据量充足时节约训练时间）
    strategy='hybrid'     : SMOTE + 欠采样（平衡效率与信息量）

    注意：重采样后的分布仅用于训练，val/test 保持原始分布以评估真实泛化性能。
    """
    print(f"\n[不平衡] 训练集分布: {dict(y_train.value_counts().sort_index())}")

    if strategy == 'none':
        print("[不平衡] 跳过重采样，建议模型使用 class_weight='balanced'")
        return X_train, y_train

    if strategy == 'smote':
        X_res, y_res = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_train, y_train)

    elif strategy == 'undersample':
        X_res, y_res = RandomUnderSampler(random_state=42).fit_resample(X_train, y_train)

    elif strategy == 'hybrid':
        target = int(y_train.value_counts().median())
        max_n  = int(y_train.value_counts().max() * 0.8)
        over_s  = {k: max(v, target) for k, v in y_train.value_counts().items()}
        under_s = {k: max_n for k in y_train.unique()}
        pipe = ImbPipeline([
            ('over',  SMOTE(sampling_strategy=over_s,  random_state=42)),
            ('under', RandomUnderSampler(sampling_strategy=under_s, random_state=42))
        ])
        X_res, y_res = pipe.fit_resample(X_train, y_train)

    else:
        raise ValueError(f"未知 strategy: {strategy}")

    print(f"[不平衡] 重采样后分布: {dict(pd.Series(y_res).value_counts().sort_index())}")
    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res)


# ─────────────────────────────────────────────
# 13. 保存处理结果
# ─────────────────────────────────────────────
def save_processed(X_train, X_val, X_test, y_train, y_val, y_test,
                   scaler=None, log_cols=None, selected_features=None):
    """保存 train/val/test CSV 及预处理元信息 JSON。"""
    for X, y, name in [(X_train, y_train, 'train'),
                       (X_val,   y_val,   'val'),
                       (X_test,  y_test,  'test')]:
        out = X.copy()
        out[TARGET_COL] = y.values
        path = os.path.join(OUTPUT_DIR, f'{name}.csv')
        out.to_csv(path, index=False)
        print(f"[保存] {name}.csv  shape={out.shape}  -> {path}")

    meta = {
        'features':          X_train.columns.tolist(),
        'target':            TARGET_COL,
        'log_transformed':   log_cols or [],
        'scaler':            scaler.__class__.__name__ if scaler else 'None',
        'selected_features': selected_features,
        'n_train': len(X_train), 'n_val': len(X_val), 'n_test': len(X_test),
        'class_distribution_train': dict(y_train.value_counts().sort_index().astype(int)),
    }
    meta_path = os.path.join(OUTPUT_DIR, 'preprocess_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f"[保存] 元信息 -> {meta_path}")


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────
def run_preprocessing(
    outlier_method:     str  = 'iqr',    # Winsorization 方法: 'iqr' | 'zscore'
    log_transform:      bool = False,    # 是否对偏态特征做 log1p（线性/神经网络设 True）
    scale_method:       str  = 'none',   # 缩放方法: 'none' | 'robust' | 'standard'
    imbalance_strategy: str  = 'none',   # 不平衡策略: 'none' | 'smote' | 'undersample' | 'hybrid'
    feature_select:     str  = 'all',    # 特征选择: 'all' | 'mutual_info'
    top_k_features:     int  = 10,       # mutual_info 时保留的特征数
    drop_redundant:     bool = True,     # 是否删除冗余特征（AFR/Speed）
):
    """
    完整预处理流水线（13 步）。

    ┌─────────────────────────────────────────────────────────────┐
    │  推荐配置速查表                                              │
    ├──────────────────┬──────────────────────────────────────────┤
    │ 树模型            │ log_transform=False, scale='none',       │
    │ RF/XGB/LGB       │ imbalance='none', feature='all'          │
    │                  │ 模型设置 class_weight='balanced'          │
    ├──────────────────┬──────────────────────────────────────────┤
    │ 线性模型          │ log_transform=True, scale='robust',      │
    │ LR/SVM/KNN       │ imbalance='smote', feature='mutual_info' │
    ├──────────────────┬──────────────────────────────────────────┤
    │ 神经网络 MLP      │ log_transform=True, scale='robust',      │
    │                  │ imbalance='none'（加权损失函数）           │
    └──────────────────┴──────────────────────────────────────────┘
    """
    print("=" * 62)
    print("  EngineFaultDB 预处理流水线  (C14NE 发动机故障数据集)")
    print("=" * 62)

    # Step 1: 加载与校验
    df = load_and_validate(DATA_PATH)

    # Step 2: 缺失值处理（实测无缺失，防御性保留）
    df = handle_missing(df)

    # Step 3: 删除完全重复行（实测 1 条）
    df = remove_duplicates(df)

    # Step 4: 物理约束过滤（基于实测范围修正的边界）
    df = apply_physical_bounds(df)

    # Step 5: 选择性 Winsorization（排除 CO/HC/Force/Power）
    df = winsorize_features(df, method=outlier_method)

    # Step 6: 特征工程（4 个领域知识衍生特征）
    df = feature_engineering(df)

    # Step 7: 删除冗余特征（AFR r=1.0，Speed r=0.997）
    if drop_redundant:
        df = drop_redundant_features(df, corr_threshold=0.98)

    # Step 8: 偏态 log1p 变换（CO/HC/Force/Power，skew > 1.5）
    # 注意：变换前切分，避免测试集信息影响变换参数（log1p 无参数，顺序不影响结果）
    df, log_cols = log_transform_skewed(df, apply=log_transform)

    # Step 9: 分层切分（train 80 / val 10 / test 10）
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)

    # Step 10: 特征选择（仅在训练集上评估，防止测试集泄露）
    selected = select_features(X_train, y_train,
                               method=feature_select, top_k=top_k_features)
    X_train = X_train[selected]
    X_val   = X_val[selected]
    X_test  = X_test[selected]

    # Step 11: 特征缩放（仅 fit 训练集）
    X_train, X_val, X_test, scaler = scale_features(
        X_train, X_val, X_test, method=scale_method
    )

    # Step 12: 类别不平衡处理（仅对训练集）
    X_train, y_train = handle_class_imbalance(
        X_train, y_train, strategy=imbalance_strategy
    )

    # Step 13: 保存结果
    save_processed(X_train, X_val, X_test, y_train, y_val, y_test,
                   scaler=scaler, log_cols=log_cols, selected_features=selected)

    print("\n[完成] 预处理流水线结束")
    print(f"  输出目录: {OUTPUT_DIR}")
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # 默认：树模型配置（RF / XGBoost / LightGBM）
    run_preprocessing(
        outlier_method     = 'iqr',
        log_transform      = False,   # 树模型不需要
        scale_method       = 'none',  # 树模型不需要
        imbalance_strategy = 'none',  # class_weight='balanced' 已足够
        feature_select     = 'all',
        drop_redundant     = True,
    )

    # 线性模型 / 神经网络配置（取消注释使用）
    # run_preprocessing(
    #     outlier_method     = 'iqr',
    #     log_transform      = True,       # 改善 CO/HC/Force/Power 的偏态分布
    #     scale_method       = 'robust',   # 抵抗残余离群值
    #     imbalance_strategy = 'smote',    # 过采样 Fault-1
    #     feature_select     = 'mutual_info',
    #     top_k_features     = 10,
    #     drop_redundant     = True,
    # )
