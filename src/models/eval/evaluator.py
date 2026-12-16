# 计算 Accuracy / Macro-F1 / Weighted-F1 / ROC-AUC(OVR,macro) / PR-AUC(macro) / 成本矩阵指标 等
# -*- coding: utf-8 -*-
import numpy as np
from typing import Dict, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

def default_cost_matrix(num_classes: int) -> np.ndarray:
    """
    默认成本矩阵：
      - 若为 5 类，严格返回 SCANIA 论文 Technical Validation (Table 1) 的成本矩阵；
      - 其他类数，返回对角为 0、其余为 1 的均匀成本（尽量简单直观）。
    行 = 实际类，列 = 预测类。
    """
    if num_classes == 5:
        # Paper-exact 5×5 matrix (SCANIA Technical Validation Table 1)
        return np.array([
            [0,   7,   8,   9,   10],   # Actual 0
            [200, 0,   7,   8,   9 ],   # Actual 1
            [300, 200, 0,   7,   8 ],   # Actual 2
            [400, 300, 200, 0,   7 ],   # Actual 3
            [500, 400, 300, 200, 0 ],   # Actual 4
        ], dtype=float)
    # fallback：对角 0、其余 1
    C = np.ones((num_classes, num_classes), dtype=float)
    np.fill_diagonal(C, 0.0)
    return C

def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    数值稳定版 softmax，带温度参数:
      - temperature > 1.0 变平滑；< 1.0 变更尖锐
    """
    t = max(1e-6, float(temperature))
    logits = logits / t
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / np.clip(np.sum(exps, axis=1, keepdims=True), 1e-9, None)

def evaluate_classification(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    labels: Optional[np.ndarray] = None,
    cost_matrix: Optional[np.ndarray] = None,
    return_reports: bool = True,
    temperature: float = 1.0,
    risk_decision: bool = True,
    prior: Optional[np.ndarray] = None,
    prior_correction: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict:
    # y_true: (N,), logits: (N, C)
    assert logits.ndim == 2, "logits should be (N, C)"
    N, C = logits.shape
    # logits → 概率，支持温度缩放
    probs = _softmax(logits, temperature=float(temperature))  # shape (N, C)

    # —— 先验修正（可选）——
    # 方案 A：传入决策用先验 prior（直接按先验重权，适合已知评估分布）
    if prior is not None:
        prior = np.asarray(prior, dtype=float).reshape(1, -1)
        assert prior.shape[1] == C, "prior size must equal num classes"
        probs = probs * np.clip(prior, 1e-12, None)
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

    # 方案 B：train→eval 的先验校正 (pi_eval / pi_train)
    if prior_correction is not None:
        pi_train, pi_eval = prior_correction
        pi_train = np.asarray(pi_train, dtype=float).reshape(1, -1)
        pi_eval = np.asarray(pi_eval, dtype=float).reshape(1, -1)
        assert pi_train.shape[1] == C and pi_eval.shape[1] == C, "prior vectors must have length C"
        ratio = np.clip(pi_eval, 1e-12, None) / np.clip(pi_train, 1e-12, None)
        probs = probs * ratio
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

    # 成本矩阵默认
    if cost_matrix is None:
        cost_matrix = default_cost_matrix(C)
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    assert cost_matrix.shape == (C, C), "cost_matrix must be CxC"

    # —— 决策策略 ——
    if risk_decision:
        # 贝叶斯风险最小化：risk = P @ C
        risks = probs @ cost_matrix  # shape (N, C)
        preds = np.argmin(risks, axis=1)
    else:
        # 直接以概率最大进行判别
        preds = np.argmax(probs, axis=1)

    # 若未显式传入类别索引，默认使用 [0..C-1]；
    if labels is None:
        labels = np.arange(C)

    # —— 基础分类指标 ——
    acc = accuracy_score(y_true, preds, sample_weight=sample_weight)
    p, r, f1_macro, _ = precision_recall_fscore_support(
        y_true, preds, labels=labels, average="macro", zero_division=0, sample_weight=sample_weight
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, preds, labels=labels, average="weighted", zero_division=0, sample_weight=sample_weight
    )

    # —— 成本指标（基于混淆矩阵与成本矩阵逐元素相乘） ——
    cm = confusion_matrix(y_true, preds, labels=labels, sample_weight=sample_weight)
    mis_cost = float((cm * cost_matrix).sum())
    avg_cost = mis_cost / (cm.sum() + 1e-8)

    # —— AUC 类指标（若数据缺类则安全跳过） ——
    roc_auc_macro = None
    pr_auc_macro = None
    try:
        # multi-class 需要传 one-vs-rest 概率
        roc_auc_macro = roc_auc_score(y_true, probs, average="macro", multi_class="ovr")
    except Exception:
        pass
    try:
        # PR-AUC 按类求再 macro 平均
        ap_list = []
        for c in labels:
            y_bin = (y_true == c).astype(int)
            # 若该类在 y_true 完全缺失，跳过
            if y_bin.sum() == 0:
                continue
            ap_list.append(average_precision_score(y_bin, probs[:, c]))
        if ap_list:
            pr_auc_macro = float(np.mean(ap_list))
    except Exception:
        pass

    # —— Binary AUC (若为二分类) ——
    if C == 2:
        try:
            pos_idx = 1 if (labels is None or (len(labels) == 2 and labels[1] == 1)) else int(labels[-1])
            roc_auc_bin = roc_auc_score(y_true, probs[:, pos_idx], sample_weight=sample_weight)
            pr_auc_pos = average_precision_score((y_true == pos_idx).astype(int), probs[:, pos_idx], sample_weight=sample_weight)
            out_extra_binary = {"roc_auc_binary": float(roc_auc_bin), "pr_auc_pos": float(pr_auc_pos)}
        except Exception:
            out_extra_binary = {}
    else:
        out_extra_binary = {}

    # 汇总输出；必要时仅使用其中关键字段（例如 Avg Cost / Vehicle）
    out = {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "misclassification_cost": float(mis_cost),
        "avg_cost_per_vehicle": float(avg_cost),
    }
    if roc_auc_macro is not None:
        out["roc_auc_ovr_macro"] = float(roc_auc_macro)
    if pr_auc_macro is not None:
        out["pr_auc_macro"] = float(pr_auc_macro)

    out.update(out_extra_binary)

    # 需要详细报告时，返回混淆矩阵与 classification_report；
    if return_reports:
        out["confusion_matrix"] = cm.tolist()
        # classification_report 返回字符串，适合打印；若需要结构化可以另外解析
        out["classification_report"] = classification_report(
            y_true, preds, labels=labels, zero_division=0
        )
    return out