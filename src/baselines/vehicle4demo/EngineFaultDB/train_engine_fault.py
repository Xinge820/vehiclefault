"""
EngineFaultDB 模型训练脚本
==========================
任务类型：多分类（4 类：Normal / Fault-1 / Fault-2 / Fault-3）
数据来源：preprocess4engine.py → run_preprocessing()

依赖安装：
    pip install scikit-learn xgboost lightgbm tqdm joblib imbalanced-learn

支持模型（可通过 ENABLED_MODELS 开关控制）：
    01. Logistic Regression        — 线性基线
    02. Decision Tree              — 单树基线
    03. Random Forest              — 集成树（推荐 ★★★）
    04. Extra Trees                — 极端随机树（比 RF 更快）
    05. Gradient Boosting (GBDT)   — sklearn 实现
    06. XGBoost                    — 梯度提升（推荐 ★★★）
    07. LightGBM                   — 高效梯度提升（推荐 ★★★）
    08. SVM (RBF)                  — 支持向量机（大数据集较慢）
    09. K-Nearest Neighbors        — 距离模型
    10. MLP                        — 多层感知器（神经网络）

评估指标（多分类）：
    - Accuracy（总体准确率）
    - Macro F1-Score（主指标，对少数类 Fault-1 敏感）
    - Weighted F1-Score（考虑类别频率的加权 F1）
    - Macro Precision / Macro Recall
    - Per-class F1（逐类别 F1：Normal / Fault-1 / Fault-2 / Fault-3）
    - Cohen's Kappa（衡量分类一致性）
    - ROC-AUC（One-vs-Rest，macro 平均）
    - Confusion Matrix（热力图保存）

输出文件：
    model/
    ├── {model_name}.pkl           — 保存的模型（joblib）
    ├── results/
    │   ├── metrics_summary.csv    — 所有模型指标汇总
    │   ├── confusion_{name}.png   — 混淆矩阵图
    │   └── training_log.txt       — 完整训练日志
"""

import os
import sys
import time
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                     # 非交互后端，避免 GUI 依赖
import matplotlib.pyplot as plt
import joblib

from datetime import datetime
from tqdm.auto import tqdm

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import (RandomForestClassifier,
                                     ExtraTreesClassifier,
                                     GradientBoostingClassifier)
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.preprocessing   import label_binarize
from sklearn.metrics         import (accuracy_score, f1_score,
                                     precision_score, recall_score,
                                     cohen_kappa_score, roc_auc_score,
                                     confusion_matrix, classification_report)

# 可选依赖（缺包时自动跳过对应模型）
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[警告] xgboost 未安装，XGBoost 模型将跳过。pip install xgboost")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[警告] lightgbm 未安装，LightGBM 模型将跳过。pip install lightgbm")

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 导入预处理模块
# ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess4engine import run_preprocessing

# ─────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, 'model')
RESULT_DIR  = os.path.join(MODEL_DIR, 'results')
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 日志配置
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

# ─────────────────────────────────────────────
# 类别标签
# ─────────────────────────────────────────────
CLASSES      = [0, 1, 2, 3]
CLASS_NAMES  = ['Normal', 'Fault-1', 'Fault-2', 'Fault-3']

# ─────────────────────────────────────────────
# 模型启用开关（设为 False 跳过该模型）
# ─────────────────────────────────────────────
ENABLED_MODELS = {
    'LogisticRegression':    True,
    'DecisionTree':          True,
    'RandomForest':          True,
    'ExtraTrees':            True,
    'GradientBoosting':      True,
    'XGBoost':               True,
    'LightGBM':              True,
    'SVM_RBF':               False,   # 55k 样本下训练较慢，默认关闭
    'KNN':                   True,
    'MLP':                   True,
}

# ─────────────────────────────────────────────
# XGBoost / LightGBM 进度条回调
# ─────────────────────────────────────────────
class XGBTQDMCallback(xgb.callback.TrainingCallback if HAS_XGB else object):
    """XGBoost 训练进度条回调（每轮更新一次 tqdm）。"""
    def __init__(self, total: int, desc: str = 'XGBoost'):
        self.pbar = tqdm(total=total, desc=desc, unit='round',
                         bar_format='{l_bar}{bar:30}{r_bar}')

    def after_iteration(self, model, epoch, evals_log) -> bool:
        self.pbar.update(1)
        if evals_log:
            # 展示最近一轮的验证集 mlogloss（如有）
            for dataset, metrics in evals_log.items():
                for metric, values in metrics.items():
                    self.pbar.set_postfix({f'{dataset}-{metric}': f'{values[-1]:.4f}'})
        return False

    def after_training(self, model):
        self.pbar.close()
        return model


def _lgb_tqdm_callback(pbar: tqdm):
    """LightGBM 训练进度条回调工厂函数。"""
    def _callback(env):
        pbar.update(1)
        if env.evaluation_result_list:
            name, _, value, _ = env.evaluation_result_list[0]
            pbar.set_postfix({name: f'{value:.4f}'})
    _callback.order = 10
    return _callback


# ─────────────────────────────────────────────
# 增量进度条训练（RF / ExtraTrees / GBM）
# ─────────────────────────────────────────────
def fit_ensemble_with_progress(clf, X_train, y_train,
                                n_estimators: int, batch: int = 10,
                                desc: str = 'trees') -> object:
    """
    通过 warm_start + 批量增量拟合实现集成树的进度条显示。
    batch: 每步新增的树数量（越小进度更新越频繁，但总体稍慢）。
    """
    clf.set_params(warm_start=True, n_estimators=0)
    steps = list(range(batch, n_estimators + 1, batch))
    if steps[-1] < n_estimators:
        steps.append(n_estimators)

    pbar = tqdm(steps, desc=desc, unit='trees',
                bar_format='{l_bar}{bar:30}{r_bar}')
    for n in pbar:
        clf.set_params(n_estimators=n)
        clf.fit(X_train, y_train)
        pbar.set_postfix({'n_estimators': n})
    pbar.close()
    return clf


def fit_gbm_with_progress(clf, X_train, y_train,
                           n_estimators: int, batch: int = 5,
                           desc: str = 'GBM') -> object:
    """sklearn GradientBoostingClassifier 增量进度条。"""
    return fit_ensemble_with_progress(clf, X_train, y_train,
                                       n_estimators, batch, desc)


# ─────────────────────────────────────────────
# 模型定义（全部使用多分类兼容配置）
# ─────────────────────────────────────────────
def build_models() -> dict:
    """
    返回模型字典。
    所有模型均设置 class_weight='balanced'（适用于轻度不平衡，不平衡比 1.45）
    或等价的 scale_pos_weight / is_unbalance 参数。

    超参数说明（均为经验值，建议后续做 GridSearch / Optuna 调优）：
      - RF/ET/XGB/LGB: n_estimators=300（精度与速度的平衡点）
      - RF/ET: max_features='sqrt'（随机子空间，防过拟合）
      - XGB: max_depth=6, lr=0.1（默认配置，稳定性好）
      - LGB: num_leaves=63（2^6-1，略深于 XGB 的 depth=6）
      - MLP: (256, 128, 64)（三层隐藏层，适合本数据集规模）
      - SVM: C=10, gamma='scale'（RBF 核，数据标准化后效果好）
    """
    models = {}

    # ── 线性基线 ──
    models['LogisticRegression'] = {
        'clf': LogisticRegression(
            multi_class='multinomial',  # softmax 多分类
            solver='lbfgs',
            max_iter=1000,
            C=1.0,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ),
        'fit_fn': 'default',
        'preprocess': 'linear',         # 提示：此模型需 log1p + RobustScaler
    }

    # ── 单树基线 ──
    models['DecisionTree'] = {
        'clf': DecisionTreeClassifier(
            max_depth=None,
            class_weight='balanced',
            random_state=42,
        ),
        'fit_fn': 'default',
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
        'fit_fn': 'rf_progress',        # 使用增量进度条
        'n_estimators': 300,
        'batch': 30,
        'preprocess': 'tree',
    }

    # ── 极端随机树（速度更快） ──
    models['ExtraTrees'] = {
        'clf': ExtraTreesClassifier(
            n_estimators=300,
            max_features='sqrt',
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ),
        'fit_fn': 'rf_progress',
        'n_estimators': 300,
        'batch': 30,
        'preprocess': 'tree',
    }

    # ── sklearn GBDT ──
    models['GradientBoosting'] = {
        'clf': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        ),
        'fit_fn': 'gbm_progress',
        'n_estimators': 200,
        'batch': 10,
        'preprocess': 'tree',
    }

    # ── XGBoost（推荐） ──
    if HAS_XGB:
        models['XGBoost'] = {
            'clf': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric='mlogloss',
                tree_method='hist',     # 快速直方图算法
                device='cpu',
                random_state=42,
                n_jobs=-1,
            ),
            'fit_fn': 'xgb_progress',
            'n_estimators': 300,
            'preprocess': 'tree',
        }

    # ── LightGBM（推荐，速度最快） ──
    if HAS_LGB:
        models['LightGBM'] = {
            'clf': lgb.LGBMClassifier(
                n_estimators=300,
                num_leaves=63,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            'fit_fn': 'lgb_progress',
            'n_estimators': 300,
            'preprocess': 'tree',
        }

    # ── SVM（RBF 核，大数据集较慢，默认关闭） ──
    models['SVM_RBF'] = {
        'clf': SVC(
            kernel='rbf',
            C=10.0,
            gamma='scale',
            class_weight='balanced',
            probability=True,           # 支持 ROC-AUC 计算
            random_state=42,
        ),
        'fit_fn': 'default',
        'preprocess': 'linear',         # 需要标准化
    }

    # ── KNN ──
    models['KNN'] = {
        'clf': KNeighborsClassifier(
            n_neighbors=7,
            weights='distance',
            metric='minkowski',
            n_jobs=-1,
        ),
        'fit_fn': 'default',
        'preprocess': 'linear',         # KNN 对量纲敏感，需缩放
    }

    # ── MLP（神经网络） ──
    models['MLP'] = {
        'clf': MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=1e-4,                 # L2 正则化
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,        # 验证集早停，防过拟合
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=42,
            verbose=False,
        ),
        'fit_fn': 'default',
        'preprocess': 'linear',
    }

    return models


# ─────────────────────────────────────────────
# 评估函数（多分类指标）
# ─────────────────────────────────────────────
def evaluate(clf, X_test: pd.DataFrame, y_test: pd.Series,
             model_name: str) -> dict:
    """
    计算全套多分类评估指标。

    主指标：Macro F1-Score（兼顾各类别，对 Fault-1 少数类敏感）
    辅助指标：
      - Accuracy, Weighted F1, Macro Precision/Recall
      - Per-class F1（逐类别 F1，重点关注 Fault-1 召回率）
      - Cohen's Kappa（一致性指标，> 0.8 为强一致）
      - ROC-AUC OvR macro（需要 predict_proba 支持）
    """
    y_pred = clf.predict(X_test)

    # 概率预测（用于 ROC-AUC）
    roc_auc = None
    if hasattr(clf, 'predict_proba'):
        y_prob = clf.predict_proba(X_test)
        y_bin  = label_binarize(y_test, classes=CLASSES)
        try:
            roc_auc = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='macro')
        except Exception:
            roc_auc = None

    # 逐类别 F1
    f1_per_class = f1_score(y_test, y_pred, labels=CLASSES,
                             average=None, zero_division=0)

    metrics = {
        'Model':             model_name,
        'Accuracy':          round(accuracy_score(y_test, y_pred), 4),
        'Macro_F1':          round(f1_score(y_test, y_pred, average='macro',    zero_division=0), 4),
        'Weighted_F1':       round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4),
        'Macro_Precision':   round(precision_score(y_test, y_pred, average='macro',    zero_division=0), 4),
        'Macro_Recall':      round(recall_score(y_test, y_pred,    average='macro',    zero_division=0), 4),
        'Cohens_Kappa':      round(cohen_kappa_score(y_test, y_pred), 4),
        'ROC_AUC_OvR':       round(roc_auc, 4) if roc_auc is not None else 'N/A',
        # 逐类别 F1
        'F1_Normal':         round(f1_per_class[0], 4),
        'F1_Fault1':         round(f1_per_class[1], 4),
        'F1_Fault2':         round(f1_per_class[2], 4),
        'F1_Fault3':         round(f1_per_class[3], 4),
    }
    return metrics, y_pred


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_dir: str):
    """绘制并保存归一化混淆矩阵热力图。"""
    import seaborn as sns
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)   # 按行归一化

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_title(f'{model_name} — Confusion Matrix (Normalized)', fontsize=12, fontweight='bold')
    plt.tight_layout()

    path = os.path.join(save_dir, f'confusion_{model_name}.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path


# ─────────────────────────────────────────────
# 主训练流程
# ─────────────────────────────────────────────
def train_all(preprocess_cfg: dict = None):
    """
    完整训练流程：
      1. 调用预处理流水线获取数据
      2. 遍历所有启用模型：训练 → 评估 → 保存
      3. 汇总指标，生成排名表
      4. 打印最终建议

    preprocess_cfg: 传递给 run_preprocessing() 的参数字典（可选）
    """
    logger.info("=" * 65)
    logger.info("  EngineFaultDB 模型训练  —  多分类故障诊断")
    logger.info(f"  启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 65)

    # ── Step 1: 预处理 ──────────────────────────────────────────
    logger.info("\n[预处理] 开始数据预处理流水线...")
    cfg = preprocess_cfg or {
        'outlier_method':     'iqr',
        'log_transform':      False,   # 树模型默认不变换
        'scale_method':       'none',  # 树模型不需要缩放
        'imbalance_strategy': 'none',
        'feature_select':     'all',
        'drop_redundant':     True,
    }
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = run_preprocessing(**cfg)

    # 合并 train + val（val 仅用于早停类模型，其他模型合并训练以最大化数据）
    X_train_full = pd.concat([X_train, X_val], ignore_index=True)
    y_train_full = pd.concat([y_train, y_val], ignore_index=True)
    logger.info(f"[预处理] 完成  Train+Val={len(X_train_full)} | Test={len(X_test)}")

    # ── Step 2: 构建模型 ─────────────────────────────────────────
    all_models = build_models()
    active_models = {
        name: cfg_m for name, cfg_m in all_models.items()
        if ENABLED_MODELS.get(name, False)
        and (name != 'XGBoost'  or HAS_XGB)
        and (name != 'LightGBM' or HAS_LGB)
    }
    logger.info(f"\n[模型] 启用 {len(active_models)} 个模型: {list(active_models.keys())}")

    # ── Step 3: 遍历训练 ─────────────────────────────────────────
    all_metrics = []
    saved_models = {}

    outer_bar = tqdm(active_models.items(),
                     desc='模型进度', unit='model',
                     bar_format='{l_bar}{bar:25}{r_bar}',
                     position=0, leave=True)

    for model_name, model_cfg in outer_bar:
        outer_bar.set_description(f'训练中: {model_name:<22}')
        clf    = model_cfg['clf']
        fit_fn = model_cfg['fit_fn']

        # 对 MLP 等早停模型用 X_train（含 validation_fraction 内置切分）
        # 对其余模型用合并后的 X_train_full（更多数据）
        use_full = fit_fn in ('default', 'xgb_progress', 'lgb_progress',
                              'rf_progress', 'gbm_progress')
        X_fit = X_train_full if (use_full and 'early_stopping' not in str(clf.get_params())) else X_train
        y_fit = y_train_full if (use_full and 'early_stopping' not in str(clf.get_params())) else y_train
        # MLP 使用内置早停，用 X_train（含验证集）
        if model_name == 'MLP':
            X_fit, y_fit = X_train, y_train

        t0 = time.time()
        logger.info(f"\n{'─'*55}")
        logger.info(f"[{model_name}] 开始训练  (n_train={len(X_fit)})")

        # ── 按 fit_fn 调用对应训练函数 ──
        if fit_fn == 'rf_progress':
            clf = fit_ensemble_with_progress(
                clf, X_fit.values, y_fit.values,
                n_estimators=model_cfg['n_estimators'],
                batch=model_cfg.get('batch', 20),
                desc=f'{model_name:>18} [{"▓"*20}]'
            )

        elif fit_fn == 'gbm_progress':
            clf = fit_gbm_with_progress(
                clf, X_fit.values, y_fit.values,
                n_estimators=model_cfg['n_estimators'],
                batch=model_cfg.get('batch', 10),
                desc=f'{model_name:>18} [{"▓"*20}]'
            )

        elif fit_fn == 'xgb_progress':
            n_rounds = model_cfg['n_estimators']
            callback = XGBTQDMCallback(
                total=n_rounds,
                desc=f'{model_name:>18} [{"▓"*20}]'
            )
            # XGBoost 早停用 eval_set
            clf.set_params(callbacks=[callback])
            clf.fit(X_fit.values, y_fit.values,
                    eval_set=[(X_val.values, y_val.values)],
                    verbose=False)

        elif fit_fn == 'lgb_progress':
            n_rounds = model_cfg['n_estimators']
            pbar = tqdm(total=n_rounds,
                        desc=f'{model_name:>18} [{"▓"*20}]',
                        unit='round',
                        bar_format='{l_bar}{bar:30}{r_bar}')
            clf.fit(X_fit.values, y_fit.values,
                    eval_set=[(X_val.values, y_val.values)],
                    callbacks=[lgb.early_stopping(20, verbose=False),
                                lgb.log_evaluation(-1),
                                _lgb_tqdm_callback(pbar)])
            pbar.close()

        else:  # 'default'：单次 fit，用 tqdm 包装外层显示
            with tqdm(total=1,
                      desc=f'{model_name:>18} [{"▓"*20}]',
                      bar_format='{l_bar}{bar:30}{r_bar}',
                      position=1, leave=False) as pbar:
                clf.fit(X_fit.values, y_fit.values)
                pbar.update(1)

        elapsed = time.time() - t0
        logger.info(f"[{model_name}] 训练完成  耗时={elapsed:.1f}s")

        # ── 评估 ──
        metrics, y_pred = evaluate(clf, X_test, y_test, model_name)
        metrics['Train_Time_s'] = round(elapsed, 1)

        logger.info(f"[{model_name}] 测试集结果:")
        logger.info(f"  Accuracy     = {metrics['Accuracy']}")
        logger.info(f"  Macro F1     = {metrics['Macro_F1']}  ★ 主指标")
        logger.info(f"  Weighted F1  = {metrics['Weighted_F1']}")
        logger.info(f"  Kappa        = {metrics['Cohens_Kappa']}")
        logger.info(f"  ROC-AUC(OvR) = {metrics['ROC_AUC_OvR']}")
        logger.info(f"  Per-class F1: Normal={metrics['F1_Normal']}  Fault-1={metrics['F1_Fault1']}  "
                    f"Fault-2={metrics['F1_Fault2']}  Fault-3={metrics['F1_Fault3']}")

        # 详细分类报告
        report = classification_report(y_test, y_pred,
                                        target_names=CLASS_NAMES, digits=4)
        logger.info(f"\n{report}")

        # ── 混淆矩阵 ──
        cm_path = plot_confusion_matrix(y_test, y_pred, model_name, RESULT_DIR)
        logger.info(f"[{model_name}] 混淆矩阵已保存: {cm_path}")

        # ── 保存模型 ──
        # XGBoost 训练后 callbacks 仍存在 clf 参数中，tqdm 持有 TextIOWrapper
        # 无法被 pickle，保存前必须清除
        if fit_fn == 'xgb_progress' and HAS_XGB:
            clf.set_params(callbacks=[])
        model_path = os.path.join(MODEL_DIR, f'{model_name}.pkl')
        joblib.dump(clf, model_path)
        logger.info(f"[{model_name}] 模型已保存: {model_path}")

        all_metrics.append(metrics)
        saved_models[model_name] = clf

    outer_bar.close()

    # ── Step 4: 汇总指标 ─────────────────────────────────────────
    results_df = pd.DataFrame(all_metrics)
    results_df = results_df.sort_values('Macro_F1', ascending=False).reset_index(drop=True)
    results_df.index += 1          # 排名从 1 开始

    csv_path = os.path.join(RESULT_DIR, 'metrics_summary.csv')
    results_df.to_csv(csv_path, index_label='Rank')
    logger.info(f"\n[汇总] 指标已保存: {csv_path}")

    # ── 打印排名表 ────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("  模型性能排名（按 Macro F1 降序）")
    logger.info("=" * 65)

    show_cols = ['Model', 'Accuracy', 'Macro_F1', 'Weighted_F1',
                 'Cohens_Kappa', 'F1_Fault1', 'Train_Time_s']
    logger.info(results_df[show_cols].to_string())

    best = results_df.iloc[0]
    logger.info(f"\n★ 最佳模型: {best['Model']}")
    logger.info(f"  Accuracy={best['Accuracy']}  Macro F1={best['Macro_F1']}  "
                f"Kappa={best['Cohens_Kappa']}")

    # 检查 Fault-1 召回（漏检代价最高）
    logger.info("\n[重点关注] Fault-1 逐模型 F1（Fault-1 样本最少，漏检代价高）:")
    fault1_df = results_df[['Model', 'F1_Fault1', 'Macro_F1']].copy()
    logger.info(fault1_df.to_string(index=False))

    logger.info("\n" + "=" * 65)
    logger.info(f"  全部结果保存至: {RESULT_DIR}")
    logger.info(f"  模型文件保存至: {MODEL_DIR}")
    logger.info("=" * 65)

    return results_df, saved_models


# ─────────────────────────────────────────────
# 单模型推理接口（方便后续调用）
# ─────────────────────────────────────────────
def predict_single(model_name: str, X: pd.DataFrame) -> np.ndarray:
    """
    加载已保存的模型，对新数据做推理。

    参数：
      model_name : 模型名称，如 'RandomForest'
      X          : 经过与训练集相同预处理的特征 DataFrame

    返回：
      y_pred     : 预测的 Fault 类别数组 (0/1/2/3)

    示例：
      X_new = ...  # 来自 preprocess4engine 的预处理结果
      preds = predict_single('LightGBM', X_new)
    """
    model_path = os.path.join(MODEL_DIR, f'{model_name}.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}\n请先运行 train_all()")
    clf = joblib.load(model_path)
    return clf.predict(X.values)


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # ── 树模型配置（默认，无需缩放/变换） ──
    tree_cfg = dict(
        outlier_method     = 'iqr',
        log_transform      = False,
        scale_method       = 'none',
        imbalance_strategy = 'none',
        feature_select     = 'all',
        drop_redundant     = True,
    )
    results, models = train_all(preprocess_cfg=tree_cfg)

    # ── 线性/神经网络配置（取消注释以切换） ──
    # linear_cfg = dict(
    #     outlier_method     = 'iqr',
    #     log_transform      = True,       # CO/HC/Force/Power log1p 变换
    #     scale_method       = 'robust',   # RobustScaler
    #     imbalance_strategy = 'smote',    # SMOTE 过采样 Fault-1
    #     feature_select     = 'all',
    #     drop_redundant     = True,
    # )
    # results, models = train_all(preprocess_cfg=linear_cfg)
