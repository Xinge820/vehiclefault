# -*- coding: utf-8 -*-
"""
统一分类评估模块，支持：
- Accuracy / Macro-F1 / Weighted-F1
- ROC-AUC（OVR / macro）与 PR-AUC（macro）
- 基于成本矩阵的误分类成本计算（窗口级、车辆级）
- 两种决策策略：argmax 与 最小期望成本
- 与 sklearn 的 GridSearchCV 无缝对接（cost-sensitive scorer）
"""

import numpy as np
from typing import Dict, Optional, Sequence, Union
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    make_scorer,
)

ArrayLike = Union[np.ndarray, Sequence[float]]


def default_cost_matrix(num_classes: int) -> np.ndarray:
    """
    默认成本矩阵（C_ij 表示真实 i 被预测为 j 的成本）。
    - 对角线为 0（预测正确成本为 0）
    - 初步设为 1 的误判成本，后针对 5 类情形加大严重误判的惩罚
    """
    C = np.ones((num_classes, num_classes), dtype=float)
    np.fill_diagonal(C, 0.0)
    if num_classes >= 5:
        # 以下惩罚系数仅为示例，可按比赛需求调整
        C[4, 0] = 500.0
        C[3, 0] = 400.0
        C[2, 0] = 300.0
        C[1, 0] = 200.0
        # 邻近误判稍轻
        for i in range(num_classes):
            for j in range(num_classes):
                if i != j and C[i, j] == 1.0:
                    C[i, j] = 7.0 if abs(i - j) == 1 else 8.0
    return C


def _softmax(logits: np.ndarray) -> np.ndarray:
    """
    数值稳定的 softmax：先减去每行最大值避免指数溢出。
    输入 logits 形状 (N, C)，返回概率矩阵 (N, C)。
    """
    z = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(z)
    return exps / np.clip(exps.sum(axis=1, keepdims=True), 1e-12, None)


def _ensure_probs(
    arr: np.ndarray,
    *,
    is_logits: Optional[bool] = None,
    n_classes: Optional[int] = None
) -> np.ndarray:
    """
    将输入 logits 或 概率统一成 (N, C) 概率矩阵。
    - 若是一维数组（可能是被扁平化的概率／logits），根据 n_classes 重塑为二维。
    - is_logits=None 时自动检测：若每行和 ≈ 1，则当作概率，否则当作 logits。
    - 如果确定是 logits，则做 softmax。
    """
    arr = np.asarray(arr)
    # 如果是一维
    if arr.ndim == 1:
        if n_classes is None:
            raise ValueError("1D 输入必须提供 n_classes 才能 reshape")
        N = arr.size // n_classes
        if N * n_classes != arr.size:
            raise ValueError(f"无法将大小 {arr.size} reshape 为 (?, {n_classes})")
        arr = arr.reshape(N, n_classes)
    elif arr.ndim == 2:
        pass
    else:
        raise ValueError(f"不支持的输入维度：{arr.shape}")

    if is_logits is None:
        # 判断每行 sum 是否接近 1，接近即认为是概率
        row_sum = arr.sum(axis=1, keepdims=True)
        looks_prob = np.allclose(row_sum, 1.0, atol=1e-3)
        is_logits = not looks_prob

    return _softmax(arr) if is_logits else np.clip(arr, 1e-12, 1.0)


def expected_cost_decision(probs: np.ndarray, cost_matrix: np.ndarray) -> np.ndarray:
    """
    期望成本最小化的决策规则：
    对每个预测类别 j，计算 E[cost | predict=j] = sum_i p_i * C[i,j]
    选择使期望成本最小的类别 j 作为预测 output。
    输入：
      - probs: (N, C) 概率矩阵
      - cost_matrix: (C, C)
    返回：
      - preds: (N,) 最佳预测类别索引
    """
    ec = probs @ cost_matrix  # 形状 (N, C)
    return np.argmin(ec, axis=1)


def _group_average_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    C: np.ndarray
) -> (float, float):
    """
    按照 groups（如 vehicle_id）分组计算成本：
    - total_cost_group: 总误分类成本
    - avg_cost_per_group: 每组（车辆）平均成本
    """
    total = 0.0
    unique = np.unique(groups)
    for g in unique:
        mask = (groups == g)
        cm = confusion_matrix(y_true[mask], y_pred[mask], labels=np.arange(C.shape[0]))
        total += float((cm * C).sum())
    avg = total / len(unique)
    return total, avg


def evaluate_classification(
    y_true: np.ndarray,
    logits_or_proba: np.ndarray,
    *,
    labels: Optional[np.ndarray] = None,
    cost_matrix: Optional[np.ndarray] = None,
    return_reports: bool = True,
    is_logits: Optional[bool] = None,
    n_classes: Optional[int] = None,
    groups: Optional[np.ndarray] = None,
    decision_rule: str = "argmax",
) -> Dict:
    """
    统一分类评估接口。
    参数：
      - y_true: (N,) 真实类别标签
      - logits_or_proba: (N, C) 或 1D 扁平数组
      - labels: 可选类别列表（默认 [0..C-1]）
      - cost_matrix: 自定义成本矩阵；若 None 则用 default_cost_matrix
      - return_reports: 是否返回混淆矩阵、classification_report 等
      - is_logits: 指明输入是 logits（True）还是概率（False）；默认自动判断
      - n_classes: 若输入为 1D，需要提供类别总数
      - groups: 可选的分组数组（如 vehicle_id），用于车辆级成本计算
      - decision_rule: 用哪种策略做最终预测（"argmax" 或 "min_expected_cost"）

    返回字典，包含：
      - accuracy、f1_macro、f1_weighted
      - 窗口级误分类成本与平均成本
      - 若 groups 提供，还有车辆级成本
      - ROC-AUC / PR-AUC（如果类别齐全可计算）
      - 若 return_reports=True，还包括混淆矩阵与 classification_report
    """
    if n_classes is None and logits_or_proba.ndim == 2:
        n_classes = logits_or_proba.shape[1]
    probs = _ensure_probs(logits_or_proba, is_logits=is_logits, n_classes=n_classes)

    N, C = probs.shape
    if labels is None:
        labels = np.arange(C)

    Cmat = cost_matrix if cost_matrix is not None else default_cost_matrix(C)

    # 选决策策略
    if decision_rule == "argmax":
        preds = np.argmax(probs, axis=1)
    elif decision_rule == "min_expected_cost":
        preds = expected_cost_decision(probs, Cmat)
    else:
        raise ValueError(f"未知决策规则：{decision_rule}")

    # 计算基础分类指标
    acc = accuracy_score(y_true, preds)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_true, preds, labels=labels, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, preds, labels=labels, average="weighted", zero_division=0
    )

    # 窗口级混淆矩阵与成本
    cm = confusion_matrix(y_true, preds, labels=labels)
    mis_cost_total = float((cm * Cmat).sum())
    avg_cost_window = mis_cost_total / float(cm.sum() + 1e-12)

    result: Dict[str, Union[float, list, str]] = {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "misclass_cost_total_window": mis_cost_total,
        "avg_cost_per_window": avg_cost_window,
        "decision_rule": decision_rule,
    }

    # 若有 groups，计算车辆级成本
    if groups is not None:
        tcost, avg_cost_vehicle = _group_average_cost(y_true, preds, groups, Cmat)
        result["misclass_cost_total_vehicle"] = tcost
        result["avg_cost_per_vehicle"] = avg_cost_vehicle

    # ROC-AUC / PR-AUC（若类别完整才计算）
    try:
        result["roc_auc_ovr_macro"] = roc_auc_score(y_true, probs, average="macro", multi_class="ovr")
    except Exception:
        pass
    try:
        ap_list = []
        for c in labels:
            y_bin = (y_true == c).astype(int)
            if y_bin.sum() == 0:
                continue
            ap_list.append(average_precision_score(y_bin, probs[:, c]))
        if ap_list:
            result["pr_auc_macro"] = float(np.mean(ap_list))
    except Exception:
        pass

    if return_reports:
        result["confusion_matrix"] = cm.tolist()
        result["classification_report"] = classification_report(
            y_true, preds, labels=labels, zero_division=0
        )
        row_sum = cm.sum(axis=1, keepdims=True)
        norm_cm = cm / np.clip(row_sum, 1e-12, None)
        result["confusion_matrix_normalized"] = norm_cm.tolist()

    return result


def build_cost_scorer(
    cost_matrix: Optional[np.ndarray] = None,
    decision_rule: str = "min_expected_cost"
):
    """
    构建用于 sklearn GridSearchCV 的 scorer（目的是最小化平均成本）：
    - needs_proba=True：让 GridSearchCV 传入概率预测
    - greater_is_better=False：因为我们希望得分越小越好（成本最小化）
    """
    def _score_fn(y_true, y_proba, **kwargs):
        C = cost_matrix if cost_matrix is not None else default_cost_matrix(
            y_proba.shape[-1] if y_proba.ndim == 2 else None
        )
        probs = _ensure_probs(y_proba, is_logits=False, n_classes=C.shape[0])
        if decision_rule == "min_expected_cost":
            preds = expected_cost_decision(probs, C)
        else:
            preds = np.argmax(probs, axis=1)
        cm = confusion_matrix(y_true, preds, labels=np.arange(probs.shape[1]))
        avg_cost = float((cm * C).sum()) / float(cm.sum() + 1e-12)
        return avg_cost

    return make_scorer(_score_fn, greater_is_better=False, needs_proba=True)