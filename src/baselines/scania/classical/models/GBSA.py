"""
GBDT Survival (Gradient Boosting Survival Analysis) 封装

基于 scikit-survival:
    sksurv.ensemble.GradientBoostingSurvivalAnalysis

提供统一接口：
    - fit(X, time, event)
    - predict_survival(X)
    - predict_risk(X)
    - c_index(X, time, event)

说明：
    默认 loss='coxph'：输出 predict(X) 可解释为 log hazard ratio（类似 CoxPH 的线性预测）。:contentReference[oaicite:1]{index=1}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

import numpy as np

try:
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis as _SKGBSurv
    from sksurv.metrics import concordance_index_censored
    HAS_SK_SURV = True
except Exception:  # pragma: no cover
    _SKGBSurv = None
    concordance_index_censored = None
    HAS_SK_SURV = False


def _check_backend():
    if not HAS_SK_SURV:
        raise ImportError(
            "GBDT Survival 需要依赖 scikit-survival。\n"
            "请先安装依赖: pip install scikit-survival\n"
            "参考: https://scikit-survival.readthedocs.io/"
        )


def _make_y_struct(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """
    将 (time, event) 转成 scikit-survival 需要的结构化数组:
        dtype = [('event', bool), ('time', float)]
    """
    time = np.asarray(time, dtype=float).reshape(-1)
    event = np.asarray(event, dtype=bool).reshape(-1)

    if time.shape[0] != event.shape[0]:
        raise ValueError(f"time.shape[0] != event.shape[0]: {time.shape[0]} vs {event.shape[0]}")

    y = np.zeros(time.shape[0], dtype=[("event", bool), ("time", float)])
    y["event"] = event
    y["time"] = time
    return y


@dataclass
class GradientBoostingSurvival:
    """
    GBDT 生存分析封装（默认 CoxPH loss）。

    常用参数（与 sksurv.ensemble.GradientBoostingSurvivalAnalysis 对齐）:contentReference[oaicite:2]{index=2}:
      - loss: 'coxph' / 'squared' / 'ipcwls'（建议你用 'coxph'）
      - n_estimators: 树的数量
      - learning_rate: 学习率
      - max_depth: 单棵树最大深度
      - subsample: 子采样比例（<1 时是 stochastic GB）
      - min_samples_split / min_samples_leaf: 树的最小分裂/叶子样本数
      - random_state: 随机种子
    """

    loss: str = "coxph"
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 3
    subsample: float = 1.0
    min_samples_split: int = 10
    min_samples_leaf: int = 3
    max_features: Optional[str | int | float] = None
    random_state: Optional[int] = None
    verbose: int = 0

    model_: Optional[_SKGBSurv] = field(default=None, init=False, repr=False)
    times_: Optional[np.ndarray] = field(default=None, init=False)

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "GradientBoostingSurvival":
        _check_backend()

        X = np.asarray(X, dtype=float)
        y = _make_y_struct(time, event)

        m = _SKGBSurv(
            loss=self.loss,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        m.fit(X, y)
        self.model_ = m

        # CoxPH 下可用 unique_times_（预测生存/累计风险会用到）:contentReference[oaicite:3]{index=3}
        if hasattr(m, "unique_times_"):
            self.times_ = np.asarray(m.unique_times_, dtype=float)
        else:
            self.times_ = None

        return self

    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("GradientBoostingSurvival 尚未训练，请先调用 fit().")

    def predict_survival(
        self, X: np.ndarray, return_times: bool = False
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """
        返回生存曲线 S(t|x)。

        仅在 loss='coxph' 时可用。:contentReference[oaicite:4]{index=4}
        """
        self._check_fitted()
        if self.loss != "coxph":
            raise ValueError("predict_survival 仅支持 loss='coxph'。")

        X = np.asarray(X, dtype=float)
        surv = self.model_.predict_survival_function(X, return_array=True)  # (N, T) :contentReference[oaicite:5]{index=5}
        times = self.times_
        if times is None:
            # 理论上 coxph 会有 unique_times_
            times = np.arange(surv.shape[1], dtype=float)

        if return_times:
            return np.asarray(surv, dtype=float), np.asarray(times, dtype=float)
        return np.asarray(surv, dtype=float)

    def predict_risk(self, X: np.ndarray, mode: str = "raw") -> np.ndarray:
        """
        风险分数（越大通常越“早坏”）。

        对于 loss='coxph'：
          - model.predict(X) ≈ log hazard ratio（类似 CoxPH 的线性预测）:contentReference[oaicite:6]{index=6}
          - 你可以选择:
              mode='raw'  : 直接返回 log(HR)
              mode='exp'  : 返回 HR = exp(log(HR))
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        s = np.asarray(self.model_.predict(X), dtype=float)  # (N,) risk score :contentReference[oaicite:7]{index=7}

        if mode == "raw":
            return s
        if mode == "exp":
            return np.exp(s)
        raise ValueError("mode 只能是 'raw' 或 'exp'。")

    def c_index(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        risk_mode: str = "raw",
    ) -> Dict[str, Any]:
        """
        Harrell's C-index（越大越好）。
        """
        _check_backend()
        if concordance_index_censored is None:
            raise ImportError("缺少 concordance_index_censored（请检查 scikit-survival 安装）。")

        time = np.asarray(time, dtype=float).reshape(-1)
        event = np.asarray(event, dtype=bool).reshape(-1)
        risk = self.predict_risk(X, mode=risk_mode)

        result = concordance_index_censored(event, time, risk)
        return {"c_index": float(result[0]), "result_raw": result}
