

"""
Survival Support Vector Machine (SSVM) 封装

基于 scikit-survival 的 FastSurvivalSVM，提供统一接口：

    - fit(X, time, event)
    - predict_risk(X)
    - c_index(X, time, event)

依赖:
    pip install scikit-survival

参考:
    Pölsterl et al.,
    "Fast Training of Support Vector Machines for Survival Analysis",
    ECML PKDD 2015.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any

import numpy as np

try:
    from sksurv.svm import FastSurvivalSVM as _FastSurvivalSVM
    from sksurv.metrics import concordance_index_censored

    HAS_SK_SURV = True
except Exception:  # pragma: no cover - 安装缺失时走降级路线
    _FastSurvivalSVM = None
    concordance_index_censored = None
    HAS_SK_SURV = False


def _check_backend():
    if not HAS_SK_SURV:
        raise ImportError(
            "SurvivalSVM 需要依赖 scikit-survival。\n"
            "请先安装依赖: pip install scikit-survival\n"
            "参考: https://scikit-survival.readthedocs.io/"
        )


def _make_y_struct(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """将 (time, event) 转成 scikit-survival 需要的结构化数组.

    目标 dtype:
        dtype = [("event", bool), ("time", float)]
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)

    if time.shape[0] != event.shape[0]:
        raise ValueError(f"time.shape[0] != event.shape[0]: {time.shape[0]} vs {event.shape[0]}")

    y = np.zeros(time.shape[0], dtype=[("event", bool), ("time", float)])
    y["event"] = event
    y["time"] = time
    return y


@dataclass
class SurvivalSVM:
    """Linear Survival SVM (FastSurvivalSVM) 封装.

    重要参数 (与 sksurv.svm.FastSurvivalSVM 对齐):
        - alpha: 正则化系数 (越大越强的正则)
        - rank_ratio: 1.0 代表纯 ranking 目标，<1 时混合 regression 目标
        - fit_intercept: 是否学习偏置项
        - max_iter: 最大迭代轮数
        - tol: 收敛阈值
        - random_state: 随机种子

    用法示例:
        >>> ssvm = SurvivalSVM(alpha=1.0, rank_ratio=1.0)
        >>> ssvm.fit(X_train, time_train, event_train)
        >>> risk = ssvm.predict_risk(X_val)
        >>> metrics = ssvm.c_index(X_val, time_val, event_val)
    """

    alpha: float = 1.0
    rank_ratio: float = 1.0
    fit_intercept: bool = False
    max_iter: int = 20
    tol: Optional[float] = None
    random_state: Optional[int] = None
    verbose: bool = False

    model_: Optional[_FastSurvivalSVM] = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # 训练接口
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "SurvivalSVM":
        """训练 Survival SVM.

        参数:
            X: [N, D] 特征矩阵
            time: [N] 生存时间 / 观测时间
            event: [N] 事件指示 (1=事件发生, 0=删失)
        """
        _check_backend()

        X = np.asarray(X, dtype=float)
        y = _make_y_struct(time, event)

        ssvm = _FastSurvivalSVM(
            alpha=self.alpha,
            rank_ratio=self.rank_ratio,
            fit_intercept=self.fit_intercept,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        ssvm.fit(X, y)
        self.model_ = ssvm
        return self

    # ------------------------------------------------------------------
    # 内部: 检查是否已训练
    # ------------------------------------------------------------------
    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("SurvivalSVM 尚未训练，请先调用 fit().")

    # ------------------------------------------------------------------
    # 预测风险分数
    # ------------------------------------------------------------------
    def predict_raw_rank(self, X: np.ndarray) -> np.ndarray:
        """返回 FastSurvivalSVM 的原始预测 (rank 分数).

        官方说明: predict(X) 是对样本的生存时间 ranking，
        "lower ranks indicate shorter survival, higher ranks longer survival"。
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        ranks = self.model_.predict(X)
        return np.asarray(ranks, dtype=float)

    def predict_risk(self, X: np.ndarray, mode: str = "neg_rank") -> np.ndarray:
        """根据 SSVM 输出构造风险分数.

        参数:
            X: [N, D]
            mode:
                - "neg_rank": risk = -rank，rank 越小(越早坏) → risk 越大
                - "raw": 直接返回 rank，本身作为一个排序得分

        返回:
            risk: [N] 风险分数 (数值越大通常表示风险越高 / 越早坏)
        """
        ranks = self.predict_raw_rank(X)

        if mode == "neg_rank":
            # rank 越小表示生存时间越短，我们希望风险越大代表越早坏，因此取负号
            return -ranks
        elif mode == "raw":
            return ranks
        else:
            raise ValueError(f"未知的 mode: {mode}, 请选择 'neg_rank' 或 'raw'.")

    # ------------------------------------------------------------------
    # 评估: C-index
    # ------------------------------------------------------------------
    def c_index(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        mode: str = "neg_rank",
    ) -> Dict[str, Any]:
        """计算 C-index (Harrell's C).

        参数:
            X, time, event: 同 fit()
            mode: 与 predict_risk() 一致

        返回:
            dict:
                - c_index: C-index 数值
                - result_raw: 若使用 concordance_index_censored，则为其完整返回
        """
        _check_backend()

        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=bool)
        risk = self.predict_risk(X, mode=mode)

        if concordance_index_censored is None:
            # 退而求其次: 使用 FastSurvivalSVM 自带的 score (基于其内部定义的 risk)
            y = _make_y_struct(time, event)
            c_idx = float(self.model_.score(np.asarray(X, dtype=float), y))
            return {"c_index": c_idx, "result_raw": None}

        result = concordance_index_censored(event, time, risk)
        c_idx = float(result[0])
        return {
            "c_index": c_idx,
            "result_raw": result,
        }