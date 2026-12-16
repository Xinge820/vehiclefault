"""
Scania APS 故障检测 — 模型训练脚本
====================================
任务类型：二分类（Binary Classification）
    - 正类（pos=1）：APS 系统特定部件故障
    - 负类（neg=0）：非 APS 系统故障

核心特点（与多分类任务的关键差异）：
    1. 不对称代价矩阵：Total_Cost = 10×FP + 500×FN（FN 代价是 FP 的 50 倍）
       → 主指标不是 Accuracy/F1，而是 Total_Cost（越低越好）
    2. 极度类别不平衡（≈59:1）：XGBoost 设 scale_pos_weight=neg/pos
    3. 决策阈值调优：最优阈值远低于 0.5（约 0.1~0.3），需在验证集上搜索
    4. 两阶段评估：① 在验证集上找最优阈值 → ② 用该阈值在测试集上报告最终代价

数据来源：preprocess4scaniaAPS.py → run_preprocessing()

支持模型（通过 ENABLED_MODELS 控制）：
    01. Logistic Regression        — 线性基线
    02. Decision Tree              — 单树基线
    03. Random Forest              — 集成树（推荐 ★★★★）
    04. Extra Trees                — 极端随机树（噪声鲁棒性强）
    05. Gradient Boosting (GBDT)   — sklearn 实现（用 sample_weight 处理不平衡）
    06. XGBoost                    — 推荐 ★★★★★（scale_pos_weight 支持）
    07. LightGBM                   — 推荐 ★★★★★（is_unbalance 支持，最快）
    08. SVM (RBF)                  — 默认禁用（55k 样本训练极慢）
    09. KNN                        — 默认禁用（170 维近邻搜索极慢）
    10. MLP                        — 神经网络（用 sample_weight 处理不平衡）

评估指标（二分类 + 代价敏感）：
    主指标：Total_Cost = 10×FP + 500×FN
    辅助指标：Recall（FN 主要影响量）/ Precision / F1 / ROC-AUC / Accuracy
    阈值对比：Default(0.5) vs Optimal（验证集搜索）

IDA 2016 竞赛基准（测试集 16,000 样本）：
    第 1 名：Total_Cost = 9,920   (FP=542, FN=9)
    第 2 名：Total_Cost = 10,900  (FP=490, FN=12)
    第 3 名：Total_Cost = 11,480  (FP=398, FN=15)

输出文件：
    ScaniaAPS/model/
    ├── {ModelName}.pkl                — 训练好的模型（joblib）
    └── results/
        ├── metrics_summary.csv        — 所有模型指标汇总（按 Total_Cost 排序）
        ├── confusion_{name}.png       — 混淆矩阵（最优阈值下）
        ├── cost_curve_{name}.png      — 阈值-代价曲线
        └── training_log.txt           — 完整训练日志
"""

import os
import sys
import time
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

from datetime import datetime
from tqdm.auto import tqdm
from sklearn.linear_model   import LogisticRegression
from sklearn.tree           import DecisionTreeClassifier
from sklearn.ensemble       import (RandomForestClassifier,
                                    ExtraTreesClassifier,
                                    GradientBoostingClassifier)
from sklearn.svm            import SVC
from sklearn.neighbors      import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics        import (roc_auc_score, confusion_matrix,
                                    classification_report, f1_score,
                                    precision_score, recall_score, accuracy_score)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings('ignore')

# ── 可选依赖（缺包时自动跳过对应模型）──
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print('[警告] xgboost 未安装，XGBoost 将跳过。  pip install xgboost')

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print('[警告] lightgbm 未安装，LightGBM 将跳过。  pip install lightgbm')

# ── 引入预处理模块 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from preprocess4scaniaAPS import (
    run_preprocessing,
    total_cost,
    threshold_cost_curve,
    find_optimal_threshold,
    COST_FP, COST_FN,
)

# ─────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────
MODEL_DIR  = os.path.join(BASE_DIR, 'model')
RESULT_DIR = os.path.join(MODEL_DIR, 'results')
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 日志配置（同时写文件和终端）
LOG_PATH = os.path.join(RESULT_DIR, 'training_log.txt')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode='w', encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)

# IDA 2016 竞赛基准（测试集，供对比）
IDA_BENCHMARK = [
    {'team': 'Top-1', 'total_cost': 9920,  'fp': 542, 'fn': 9},
    {'team': 'Top-2', 'total_cost': 10900, 'fp': 490, 'fn': 12},
    {'team': 'Top-3', 'total_cost': 11480, 'fp': 398, 'fn': 15},
]

# ─────────────────────────────────────────────
# 模型启用开关
# ─────────────────────────────────────────────
ENABLED_MODELS = {
    'LogisticRegression': True,
    'DecisionTree':       True,
    'RandomForest':       True,
    'ExtraTrees':         True,
    'GradientBoosting':   True,
    'XGBoost':            True,
    'LightGBM':           True,
    'SVM_RBF':            False,   # 55k 样本训练极慢，默认禁用
    'KNN':                False,   # 170 维近邻搜索极慢，默认禁用
    'MLP':                True,
}


# ─────────────────────────────────────────────
# XGBoost / LightGBM 进度条回调
# ─────────────────────────────────────────────
class XGBTQDMCallback(xgb.callback.TrainingCallback if HAS_XGB else object):
    """XGBoost 逐轮更新 tqdm 进度条。"""
    def __init__(self, total: int, desc: str = 'XGBoost'):
        self.pbar = tqdm(total=total, desc=desc, unit='round',
                         bar_format='{l_bar}{bar:30}{r_bar}')

    def after_iteration(self, model, epoch, evals_log) -> bool:
        self.pbar.update(1)
        if evals_log:
            for dataset, metrics in evals_log.items():
                for metric, values in metrics.items():
                    self.pbar.set_postfix({f'{dataset}-{metric}': f'{values[-1]:.4f}'})
        return False

    def after_training(self, model):
        self.pbar.close()
        return model


def _lgb_tqdm_callback(pbar: tqdm):
    """LightGBM 进度条回调工厂函数（返回 callback 函数）。"""
    def _callback(env):
        pbar.update(1)
        if env.evaluation_result_list:
            name, _, value, _ = env.evaluation_result_list[0]
            pbar.set_postfix({name: f'{value:.4f}'})
    _callback.order = 10
    return _callback


# ─────────────────────────────────────────────
# 增量进度条训练（RF / ET / GBM）
# ─────────────────────────────────────────────
def fit_ensemble_with_progress(clf, X, y, n_estimators: int,
                                batch: int = 20, desc: str = 'trees',
                                sample_weight=None):
    """
    通过 warm_start + 批量增量拟合，实现集成树的进度条显示。
    sample_weight: 可选，用于 GBM 的代价敏感（RF/ET 通过 class_weight 处理）。
    """
    clf.set_params(warm_start=True, n_estimators=0)
    steps = list(range(batch, n_estimators + 1, batch))
    if not steps or steps[-1] < n_estimators:
        steps.append(n_estimators)

    pbar = tqdm(steps, desc=desc, unit='trees',
                bar_format='{l_bar}{bar:30}{r_bar}')
    for n in pbar:
        clf.set_params(n_estimators=n)
        if sample_weight is not None:
            clf.fit(X, y, sample_weight=sample_weight)
        else:
            clf.fit(X, y)
        pbar.set_postfix({'n_estimators': n})
    pbar.close()
    return clf


def fit_gbm_with_progress(clf, X, y, n_estimators: int,
                           batch: int = 10, desc: str = 'GBM',
                           sample_weight=None):
    """
    sklearn GradientBoostingClassifier 增量进度条训练。
    GBM 不支持 class_weight，需传入 sample_weight 实现代价敏感。
    """
    return fit_ensemble_with_progress(
        clf, X, y, n_estimators, batch, desc, sample_weight)


# ─────────────────────────────────────────────
# 模型构建
# ─────────────────────────────────────────────
def build_models(scale_pos_weight: float = 59.0) -> dict:
    """
    构建模型字典。
    scale_pos_weight：XGBoost/LGB 的正类权重（= neg样本数 / pos样本数）。
    默认 59（≈ 59000/1000），在 train_all() 中根据实际切分结果动态更新。

    不平衡处理策略（由 dataset_analysis.ipynb 分析结论驱动）：
      - RF / ET / LR   : class_weight='balanced'（模型内置，无需额外操作）
      - GBM / MLP      : sample_weight（在 fit 时传入，fit_fn='gbm_progress'/'mlp_sw'）
      - XGBoost        : scale_pos_weight=neg/pos（原生支持，最高效）
      - LightGBM       : is_unbalance=True（等价 scale_pos_weight，自动推断）
    """
    spw = scale_pos_weight   # 简写：scale_pos_weight

    models = {}

    # ── 线性基线 ──
    models['LogisticRegression'] = {
        'clf': LogisticRegression(
            solver='saga',           # saga 适合大规模稀疏数据（计数器特征含大量零值）
            max_iter=500,
            C=0.1,                   # 正则化（计数器特征量纲差异大，需要正则）
            class_weight='balanced', # 59:1 → 自动调整样本权重
            random_state=42,
            n_jobs=-1,
        ),
        'fit_fn':    'default',
        'preprocess': 'linear',      # 提示：此模型应使用 log_transform=True, scale='robust'
    }

    # ── 单树基线 ──
    models['DecisionTree'] = {
        'clf': DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=42,
        ),
        'fit_fn':    'default',
        'preprocess': 'tree',
    }

    # ── 随机森林（推荐） ──
    models['RandomForest'] = {
        'clf': RandomForestClassifier(
            n_estimators=300,
            max_features='sqrt',
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ),
        'fit_fn':      'rf_progress',
        'n_estimators': 300,
        'batch':        30,
        'preprocess':  'tree',
    }

    # ── 极端随机树（速度更快，噪声鲁棒性更高）──
    models['ExtraTrees'] = {
        'clf': ExtraTreesClassifier(
            n_estimators=300,
            max_features='sqrt',
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ),
        'fit_fn':      'rf_progress',
        'n_estimators': 300,
        'batch':        30,
        'preprocess':  'tree',
    }

    # ── sklearn GBDT ──
    # GBM 不支持 class_weight，通过 sample_weight 实现代价敏感
    models['GradientBoosting'] = {
        'clf': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        ),
        'fit_fn':      'gbm_progress',  # fit 时会自动传入 sample_weight
        'n_estimators': 200,
        'batch':        10,
        'use_sample_weight': True,      # 标记需要 sample_weight
        'preprocess':  'tree',
    }

    # ── XGBoost（推荐 ★★★★★）──
    if HAS_XGB:
        models['XGBoost'] = {
            'clf': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,   # 核心：59:1 不平衡的补偿权重
                eval_metric='auc',      # 用 AUC 作为早停指标（代价敏感场景更合适）
                tree_method='hist',
                device='cpu',
                random_state=42,
                n_jobs=-1,
            ),
            'fit_fn':      'xgb_progress',
            'n_estimators': 300,
            'preprocess':  'tree',
        }

    # ── LightGBM（推荐 ★★★★★，最快）──
    if HAS_LGB:
        models['LightGBM'] = {
            'clf': lgb.LGBMClassifier(
                n_estimators=300,
                num_leaves=63,          # ≈ depth=6 的叶子数
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                is_unbalance=True,      # 等价 scale_pos_weight，自动处理 59:1 不平衡
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            'fit_fn':      'lgb_progress',
            'n_estimators': 300,
            'preprocess':  'tree',
        }

    # ── SVM（默认禁用：55k × 170 维训练极慢）──
    models['SVM_RBF'] = {
        'clf': SVC(
            kernel='rbf',
            C=10.0,
            gamma='scale',
            class_weight='balanced',
            probability=True,          # 需要 predict_proba 支持阈值调优
            random_state=42,
        ),
        'fit_fn':    'default',
        'preprocess': 'linear',        # SVM 需要特征缩放
    }

    # ── KNN（默认禁用：170 维近邻搜索极慢）──
    models['KNN'] = {
        'clf': KNeighborsClassifier(
            n_neighbors=11,
            weights='distance',
            metric='euclidean',
            n_jobs=-1,
        ),
        'fit_fn':    'default',
        'preprocess': 'linear',        # KNN 需要特征缩放
    }

    # ── MLP（神经网络）──
    # MLPClassifier 不支持 class_weight，通过 sample_weight 处理不平衡
    models['MLP'] = {
        'clf': MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=1e-4,                # L2 正则
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,       # 内置早停（使用 validation_fraction=0.1）
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=42,
        ),
        'fit_fn':            'mlp_sw',  # 自定义：传入 sample_weight
        'use_sample_weight': True,
        'preprocess':        'linear',  # MLP 需要特征缩放（建议 linear_cfg）
    }

    return models


# ─────────────────────────────────────────────
# 评估函数
# ─────────────────────────────────────────────
def evaluate(clf, X, y, model_name: str,
             threshold: float = 0.5) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    在给定阈值下评估模型性能。

    返回：
        metrics (dict): 所有指标
        y_pred  (ndarray): 二元预测（0/1）
        y_prob  (ndarray): 正类概率
    """
    y_prob = clf.predict_proba(X)[:, 1]     # pos 的预测概率
    y_pred = (y_prob >= threshold).astype(int)

    cost, fp, fn, tp, tn = total_cost(y, y_pred)
    n = len(y)
    recall    = tp / (tp + fn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    accuracy  = (tp + tn) / n

    # ROC-AUC（基于概率，与阈值无关）
    try:
        roc_auc = roc_auc_score(y, y_prob)
    except Exception:
        roc_auc = float('nan')

    metrics = {
        'Model':       model_name,
        'Threshold':   round(threshold, 4),
        'Total_Cost':  cost,               # ★ 主指标（越低越好）
        'FP':          fp,
        'FN':          fn,
        'TP':          tp,
        'TN':          tn,
        'Recall':      round(recall,    4),  # FN↓ 的关键
        'Precision':   round(precision, 4),
        'F1':          round(f1,        4),
        'ROC_AUC':     round(roc_auc,   4),
        'Accuracy':    round(accuracy,  4),
    }
    return metrics, y_pred, y_prob


def find_best_threshold_on_val(clf, X_val, y_val,
                                model_name: str) -> tuple[float, pd.DataFrame]:
    """
    在验证集上遍历阈值，找到使 Total_Cost 最小的决策阈值。

    由于 FN 代价（500）是 FP 代价（10）的 50 倍，最优阈值通常远低于 0.5。
    """
    y_prob = clf.predict_proba(X_val)[:, 1]
    curve  = threshold_cost_curve(y_val, y_prob)
    best   = curve.loc[curve['total_cost'].idxmin()]
    opt_t  = float(best['threshold'])

    logger.info(f'  [{model_name}] 验证集最优阈值搜索:')
    logger.info(f'    最优阈值={opt_t:.4f}  Val_Cost={best["total_cost"]:.0f}'
                f'  FP={best["fp"]:.0f}  FN={best["fn"]:.0f}'
                f'  Recall={best["recall"]:.4f}')
    return opt_t, curve


# ─────────────────────────────────────────────
# 可视化工具
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name: str,
                           threshold: float, out_dir: str) -> str:
    """绘制并保存混淆矩阵（含代价标注）。"""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cost, fp, fn, tp, tn = total_cost(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)

    labels = ['neg（非APS故障）', 'pos（APS故障）']
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('预测类别'); ax.set_ylabel('真实类别')

    thresh_cm = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > thresh_cm else 'black'
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                    color=color, fontsize=11, fontweight='bold')

    # 代价标注
    ax.set_title(
        f'{model_name}\nThreshold={threshold:.3f}  '
        f'Total_Cost={cost:,}  (FP={fp}, FN={fn})',
        fontsize=9
    )
    fig.tight_layout()

    path = os.path.join(out_dir, f'confusion_{model_name}.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_cost_curve(curve: pd.DataFrame, model_name: str,
                    opt_threshold: float, out_dir: str) -> str:
    """绘制阈值-代价曲线和 FP/FN 折中图，标出最优阈值。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # ── 左图：Total_Cost vs Threshold ──
    axes[0].plot(curve['threshold'], curve['total_cost'],
                 color='#C44E52', lw=2, label='Total_Cost')
    opt_cost = curve.loc[curve['total_cost'].idxmin(), 'total_cost']
    axes[0].axvline(opt_threshold, color='green', linestyle='--',
                    label=f'最优阈值={opt_threshold:.3f}')
    axes[0].axhline(opt_cost, color='green', linestyle=':', alpha=0.6)

    # 标注竞赛基准线
    for bm in IDA_BENCHMARK:
        axes[0].axhline(bm['total_cost'], color='gray', linestyle='--',
                        alpha=0.5, linewidth=0.8)
        axes[0].text(0.99, bm['total_cost'], f'IDA {bm["team"]}',
                     ha='right', va='bottom', fontsize=7, color='gray',
                     transform=axes[0].get_yaxis_transform())

    axes[0].set_xlabel('决策阈值')
    axes[0].set_ylabel('Total_Cost = 10×FP + 500×FN')
    axes[0].set_title(f'{model_name} — 阈值-代价曲线')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # ── 右图：FP / FN 折中 ──
    axes[1].plot(curve['threshold'], curve['fn'],
                 color='#DD8452', lw=2, label='FN（漏报，代价×500）')
    axes[1].plot(curve['threshold'], curve['fp'] / 50,
                 color='#4C72B0', lw=2, linestyle='--',
                 label='FP÷50（缩放后对比）')
    axes[1].axvline(opt_threshold, color='green', linestyle='--',
                    alpha=0.8, label=f'最优阈值={opt_threshold:.3f}')
    axes[1].set_xlabel('决策阈值')
    axes[1].set_ylabel('次数')
    axes[1].set_title(f'{model_name} — FP/FN 折中（FN代价=FP×50）')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f'cost_curve_{model_name}.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_feature_importance(clf, feature_cols: list,
                             model_name: str, out_dir: str,
                             top_n: int = 30) -> str:
    """绘制树模型特征重要性 Top-N 图（仅适用于有 feature_importances_ 的模型）。"""
    if not hasattr(clf, 'feature_importances_'):
        return ''

    importance = pd.Series(clf.feature_importances_, index=feature_cols)
    importance = importance.sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.25)))
    ax.barh(range(len(importance)), importance.values[::-1],
            color='#4C72B0', alpha=0.85)
    ax.set_yticks(range(len(importance)))
    ax.set_yticklabels(importance.index[::-1], fontsize=7)
    ax.set_xlabel('特征重要性（Gini）')
    ax.set_title(f'{model_name} — 特征重要性 Top {top_n}')
    plt.tight_layout()

    path = os.path.join(out_dir, f'importance_{model_name}.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_summary(results_df: pd.DataFrame, out_dir: str) -> str:
    """所有模型的 Total_Cost 和 Recall 对比图（含竞赛基准线）。"""
    df = results_df.copy().reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Total_Cost 柱状图 ──
    colors = ['#55A868' if c < 10000 else '#C44E52'
              for c in df['Test_Total_Cost']]
    bars = axes[0].bar(df['Model'], df['Test_Total_Cost'],
                       color=colors, edgecolor='white', alpha=0.9)
    for bar, v in zip(bars, df['Test_Total_Cost']):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 100,
                     f'{v:,.0f}', ha='center', fontsize=8, fontweight='bold')

    # 竞赛基准线
    for bm in IDA_BENCHMARK:
        axes[0].axhline(bm['total_cost'], linestyle='--',
                        color='gray', alpha=0.6, linewidth=1)
        axes[0].text(len(df) - 0.5, bm['total_cost'] + 200,
                     f'IDA {bm["team"]} ({bm["total_cost"]:,})',
                     fontsize=7, color='gray', ha='right')

    axes[0].set_xlabel('模型'); axes[0].set_ylabel('Total_Cost（越低越好）')
    axes[0].set_title('测试集 Total_Cost 对比\n(绿色 < 10,000 = 超越竞赛 Top-1)')
    axes[0].tick_params(axis='x', rotation=30)
    axes[0].grid(axis='y', alpha=0.3)

    # ── Recall 柱状图 ──
    axes[1].bar(df['Model'], df['Test_Recall'] * 100,
                color='#4C72B0', edgecolor='white', alpha=0.9)
    axes[1].set_xlabel('模型'); axes[1].set_ylabel('Recall (%) → 最小化漏报')
    axes[1].set_title('测试集 Recall（正类召回率）对比\n(越高 FN 越少，漏报代价越低)')
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].axhline(90, linestyle='--', color='orange', alpha=0.7, label='90% 参考线')
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, 'model_comparison.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path


# ─────────────────────────────────────────────
# 主训练流程
# ─────────────────────────────────────────────
def train_all(preprocess_cfg: dict = None) -> tuple[pd.DataFrame, dict]:
    """
    完整训练流程：预处理 → 遍历模型 → 评估 → 保存。

    每个模型的评估流程（二阶段阈值）：
        ① 在验证集上搜索最优阈值（最小化 Val_Cost）
        ② 将该阈值应用于测试集，报告 Test_Cost

    返回：(results_df, trained_models)
    """
    # ── Step 1: 预处理 ──────────────────────────────────────────
    logger.info('=' * 60)
    logger.info('Scania APS 模型训练流程启动')
    logger.info(f'时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info('=' * 60)

    cfg = preprocess_cfg or {}
    X_tr, X_val, X_test, y_tr, y_val, y_test, scaler, fill_values = \
        run_preprocessing(**cfg)

    # 动态计算 scale_pos_weight（基于实际训练子集）
    n_neg = int((y_tr == 0).sum())
    n_pos = int(y_tr.sum())
    spw   = n_neg / max(n_pos, 1)
    logger.info(f'\n训练子集不平衡比: neg={n_neg}, pos={n_pos}, '
                f'scale_pos_weight={spw:.2f}')

    feature_cols = X_tr.columns.tolist()

    # ── Step 2: 构建模型（使用实际 spw）──
    all_models = build_models(scale_pos_weight=spw)

    # 更新 XGBoost 的 scale_pos_weight（build_models 用默认值构建，这里动态覆盖）
    if HAS_XGB and 'XGBoost' in all_models:
        all_models['XGBoost']['clf'].set_params(scale_pos_weight=spw)

    # 过滤禁用模型
    active_models = {
        name: cfg_m for name, cfg_m in all_models.items()
        if ENABLED_MODELS.get(name, False)
    }
    logger.info(f'\n启用模型: {list(active_models.keys())}')

    # 准备 sample_weight（GBM / MLP 用）
    sw_train = compute_sample_weight('balanced', y_tr)

    # ── Step 3: 遍历训练 ──────────────────────────────────────────
    all_metrics  = []
    saved_models = {}

    outer_bar = tqdm(active_models.items(),
                     desc='模型进度', unit='model',
                     bar_format='{l_bar}{bar:25}{r_bar}',
                     position=0, leave=True)

    for model_name, model_cfg in outer_bar:
        outer_bar.set_description(f'训练中: {model_name:<22}')
        clf    = model_cfg['clf']
        fit_fn = model_cfg['fit_fn']
        use_sw = model_cfg.get('use_sample_weight', False)

        t0 = time.time()
        logger.info(f"\n{'─'*55}")
        logger.info(f'[{model_name}] 开始训练  n_train={len(X_tr)}')

        # ── 按 fit_fn 调用对应训练方式 ──
        X_fit = X_tr.values
        y_fit = y_tr.values

        if fit_fn == 'rf_progress':
            # RF / ET：通过 class_weight='balanced' 处理不平衡，无需 sample_weight
            clf = fit_ensemble_with_progress(
                clf, X_fit, y_fit,
                n_estimators=model_cfg['n_estimators'],
                batch=model_cfg.get('batch', 20),
                desc=f'{model_name:>22}',
            )

        elif fit_fn == 'gbm_progress':
            # GBM：不支持 class_weight，传入 sample_weight
            clf = fit_gbm_with_progress(
                clf, X_fit, y_fit,
                n_estimators=model_cfg['n_estimators'],
                batch=model_cfg.get('batch', 10),
                desc=f'{model_name:>22}',
                sample_weight=sw_train,
            )

        elif fit_fn == 'xgb_progress':
            n_rounds = model_cfg['n_estimators']
            callback = XGBTQDMCallback(
                total=n_rounds,
                desc=f'{model_name:>22}',
            )
            clf.set_params(callbacks=[callback])
            clf.fit(
                X_fit, y_fit,
                eval_set=[(X_val.values, y_val.values)],
                verbose=False,
            )

        elif fit_fn == 'lgb_progress':
            n_rounds = model_cfg['n_estimators']
            pbar = tqdm(total=n_rounds, desc=f'{model_name:>22}',
                        unit='round', bar_format='{l_bar}{bar:30}{r_bar}')
            clf.fit(
                X_fit, y_fit,
                eval_set=[(X_val.values, y_val.values)],
                callbacks=[
                    lgb.early_stopping(30, verbose=False),
                    lgb.log_evaluation(-1),
                    _lgb_tqdm_callback(pbar),
                ],
            )
            pbar.close()

        elif fit_fn == 'mlp_sw':
            # MLP：不支持 class_weight，使用 sample_weight
            with tqdm(total=1, desc=f'{model_name:>22}',
                      bar_format='{l_bar}{bar:30}{r_bar}',
                      position=1, leave=False) as pbar:
                clf.fit(X_fit, y_fit, sample_weight=sw_train)
                pbar.update(1)

        else:  # 'default'
            with tqdm(total=1, desc=f'{model_name:>22}',
                      bar_format='{l_bar}{bar:30}{r_bar}',
                      position=1, leave=False) as pbar:
                clf.fit(X_fit, y_fit)
                pbar.update(1)

        elapsed = time.time() - t0
        logger.info(f'[{model_name}] 训练完成  耗时={elapsed:.1f}s')

        # ── 清除 XGBoost callbacks（含 tqdm，无法 pickle）──
        if fit_fn == 'xgb_progress' and HAS_XGB:
            clf.set_params(callbacks=[])

        # ── Step 3a: 验证集寻找最优阈值 ──
        opt_threshold, cost_curve = find_best_threshold_on_val(
            clf, X_val, y_val, model_name)

        # ── Step 3b: 默认阈值（0.5）评估（验证集 + 测试集）──
        val_metrics_50,  _, _     = evaluate(clf, X_val,  y_val,  model_name, 0.5)
        test_metrics_50, _, _     = evaluate(clf, X_test, y_test, model_name, 0.5)

        # ── Step 3c: 最优阈值评估（验证集 + 测试集）──
        val_metrics_opt,  _, _        = evaluate(clf, X_val,  y_val,  model_name, opt_threshold)
        test_metrics_opt, y_pred_opt, _ = evaluate(clf, X_test, y_test, model_name, opt_threshold)

        # ── 记录日志 ──
        logger.info(f'[{model_name}] 测试集结果:')
        logger.info(f'  阈值=0.500 (default): Cost={test_metrics_50["Total_Cost"]:,}'
                    f'  FP={test_metrics_50["FP"]}  FN={test_metrics_50["FN"]}'
                    f'  Recall={test_metrics_50["Recall"]}')
        logger.info(f'  阈值={opt_threshold:.3f} (optimal): Cost={test_metrics_opt["Total_Cost"]:,}'
                    f'  FP={test_metrics_opt["FP"]}  FN={test_metrics_opt["FN"]}'
                    f'  Recall={test_metrics_opt["Recall"]}  ★ 主指标')
        logger.info(f'  ROC-AUC={test_metrics_opt["ROC_AUC"]}  F1={test_metrics_opt["F1"]}')
        logger.info(
            f'\n{classification_report(y_test, y_pred_opt, target_names=["neg","pos"], digits=4)}'
        )

        # ── 汇总指标（合并两种阈值的关键数字）──
        summary = {
            'Model':              model_name,
            'Train_Time_s':       round(elapsed, 1),
            'Opt_Threshold':      opt_threshold,
            # 验证集（最优阈值）
            'Val_Cost_Opt':       val_metrics_opt['Total_Cost'],
            'Val_FP_Opt':         val_metrics_opt['FP'],
            'Val_FN_Opt':         val_metrics_opt['FN'],
            'Val_Recall_Opt':     val_metrics_opt['Recall'],
            # 测试集（默认阈值 0.5）
            'Test_Total_Cost_50': test_metrics_50['Total_Cost'],
            'Test_FP_50':         test_metrics_50['FP'],
            'Test_FN_50':         test_metrics_50['FN'],
            'Test_Recall_50':     test_metrics_50['Recall'],
            # 测试集（最优阈值）★ 主指标
            'Test_Total_Cost':    test_metrics_opt['Total_Cost'],
            'Test_FP':            test_metrics_opt['FP'],
            'Test_FN':            test_metrics_opt['FN'],
            'Test_TP':            test_metrics_opt['TP'],
            'Test_TN':            test_metrics_opt['TN'],
            'Test_Recall':        test_metrics_opt['Recall'],
            'Test_Precision':     test_metrics_opt['Precision'],
            'Test_F1':            test_metrics_opt['F1'],
            'Test_ROC_AUC':       test_metrics_opt['ROC_AUC'],
            'Test_Accuracy':      test_metrics_opt['Accuracy'],
        }
        all_metrics.append(summary)
        saved_models[model_name] = clf

        # ── 可视化 ──
        cm_path = plot_confusion_matrix(
            y_test, y_pred_opt, model_name, opt_threshold, RESULT_DIR)
        cc_path = plot_cost_curve(
            cost_curve, model_name, opt_threshold, RESULT_DIR)
        fi_path = plot_feature_importance(
            clf, feature_cols, model_name, RESULT_DIR)
        logger.info(f'[{model_name}] 混淆矩阵: {cm_path}')
        logger.info(f'[{model_name}] 代价曲线: {cc_path}')
        if fi_path:
            logger.info(f'[{model_name}] 特征重要性: {fi_path}')

        # ── 保存模型 ──
        model_path = os.path.join(MODEL_DIR, f'{model_name}.pkl')
        joblib.dump(clf, model_path)
        logger.info(f'[{model_name}] 模型已保存: {model_path}')

    outer_bar.close()

    # ── Step 4: 汇总指标 ─────────────────────────────────────────
    results_df = pd.DataFrame(all_metrics)
    results_df = results_df.sort_values('Test_Total_Cost', ascending=True).reset_index(drop=True)
    results_df.index += 1  # 排名从 1 开始

    csv_path = os.path.join(RESULT_DIR, 'metrics_summary.csv')
    results_df.to_csv(csv_path, index_label='Rank')
    logger.info(f'\n[汇总] 指标 CSV: {csv_path}')

    # 对比竞赛基准
    logger.info('\n' + '=' * 60)
    logger.info('模型排名（按 Test_Total_Cost 升序 = 主指标越低越好）')
    logger.info('=' * 60)
    cols_show = ['Model', 'Opt_Threshold', 'Test_Total_Cost', 'Test_FP', 'Test_FN',
                 'Test_Recall', 'Test_ROC_AUC', 'Train_Time_s']
    logger.info('\n' + results_df[cols_show].to_string())

    logger.info('\n--- IDA 2016 竞赛基准（测试集）---')
    for bm in IDA_BENCHMARK:
        logger.info(f"  {bm['team']}: Total_Cost={bm['total_cost']:,}  "
                    f"FP={bm['fp']}  FN={bm['fn']}")

    # ── Step 5: 汇总对比图 ──
    summary_plot = plot_summary(results_df, RESULT_DIR)
    logger.info(f'\n[汇总] 对比图: {summary_plot}')
    logger.info('=' * 60)
    logger.info('训练完成')

    return results_df, saved_models


# ─────────────────────────────────────────────
# 推断接口（训练后使用）
# ─────────────────────────────────────────────
def load_and_predict(model_name: str,
                     raw_row: dict,
                     threshold: float = None) -> dict:
    """
    加载保存的模型，对单条原始数据进行推断。

    参数：
        model_name : 模型名（如 'XGBoost'）
        raw_row    : 原始特征字典（与 CSV 同格式，可含 'na' 字符串）
        threshold  : 决策阈值（None 时从 metrics_summary 读取该模型最优阈值）

    返回：
        {prediction, probability, threshold, alert, label}
    """
    import json as _json
    from preprocess4scaniaAPS import predict_single, SENTINEL_THRESHOLD, HIST_GROUPS

    # 加载模型
    model_path = os.path.join(MODEL_DIR, f'{model_name}.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}')
    clf = joblib.load(model_path)

    # 加载元信息
    meta_path = os.path.join(BASE_DIR, 'processed', 'preprocess_meta.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = _json.load(f)
    feature_cols = meta['features']
    fill_values  = pd.Series(meta['fill_values_sample'])

    # 从 metrics_summary 获取该模型的最优阈值（如未指定）
    if threshold is None:
        csv_path = os.path.join(RESULT_DIR, 'metrics_summary.csv')
        if os.path.exists(csv_path):
            summary = pd.read_csv(csv_path, index_col=0)
            row = summary[summary['Model'] == model_name]
            threshold = float(row['Opt_Threshold'].iloc[0]) if len(row) > 0 else 0.5
        else:
            threshold = 0.5

    return predict_single(raw_row, feature_cols, fill_values, clf, threshold)


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────
if __name__ == '__main__':

    # ── 树模型推荐配置（XGBoost / LightGBM / RandomForest）──
    # 树模型对缺失值、偏度和量纲不敏感，无需 log1p 和缩放
    tree_cfg = dict(
        sentinel_threshold          = 2e9,
        drop_missing_threshold      = 0.80,
        missing_indicator_threshold = 0.05,
        add_hist_aggregates         = True,   # 添加直方图 sum/argmax/entropy
        drop_redundant              = True,   # 删除 cq_000/bv_000（r=1.000）
        impute_strategy             = 'median',
        log_transform               = False,  # 树模型无需 log1p
        val_size                    = 0.20,
        imbalance_strategy          = 'none', # 依赖 scale_pos_weight / class_weight
        scale_method                = 'none', # 树模型无需缩放
    )

    # ── 线性/MLP 模型配置（LogisticRegression / MLP）──
    # 取消注释并替换 tree_cfg 以使用线性配置
    # linear_cfg = dict(
    #     sentinel_threshold          = 2e9,
    #     drop_missing_threshold      = 0.80,
    #     missing_indicator_threshold = 0.05,
    #     add_hist_aggregates         = True,
    #     drop_redundant              = True,
    #     impute_strategy             = 'median',
    #     log_transform               = True,   # 线性模型需要 log1p（偏度>5 的特征）
    #     log_skew_threshold          = 5.0,
    #     val_size                    = 0.20,
    #     imbalance_strategy          = 'smote', # 线性模型建议 SMOTE
    #     scale_method                = 'robust', # RobustScaler 对极值鲁棒
    # )

    results, models = train_all(preprocess_cfg=tree_cfg)

    # ── 打印最终排名摘要 ──
    print('\n' + '=' * 70)
    print('最终排名（主指标：Test_Total_Cost = 10×FP + 500×FN，越低越好）')
    print('=' * 70)
    show_cols = ['Model', 'Opt_Threshold', 'Test_Total_Cost',
                 'Test_FP', 'Test_FN', 'Test_Recall', 'Test_ROC_AUC']
    print(results[show_cols].to_string())
    print('\nIDA 2016 基准: Top-1=9,920 | Top-2=10,900 | Top-3=11,480')
