"""
Random Survival Forest (RSF) wrapper.

本文件实现了一个简单的 RSF 接口，基于 `scikit-survival` 的
`RandomSurvivalForest`，方便在本项目中统一调用。

依赖:
    pip install scikit-survival

核心接口:
    - RandomSurvivalForest.fit(X, time, event)
    - RandomSurvivalForest.predict_survival(X)
    - RandomSurvivalForest.predict_risk(X)

说明:
    这里不重新造轮子实现完整的生存树生长 & log-rank 分裂，
    而是做一个干净的封装，专心把输入输出格式、常用方法统一好。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

import numpy as np

try:
    # 主实现: 使用 scikit-survival 的 RSF
    from sksurv.ensemble import RandomSurvivalForest as _SKRandomSurvivalForest
    from sksurv.metrics import concordance_index_censored

    HAS_SK_SURV = True
except Exception:  # pragma: no cover - 安装缺失时走降级路线
    _SKRandomSurvivalForest = None
    concordance_index_censored = None
    HAS_SK_SURV = False


def _check_backend():
    if not HAS_SK_SURV:
        raise ImportError(
            "RandomSurvivalForest 需要依赖 scikit-survival。\n"
            "请先安装依赖: pip install scikit-survival\n"
            "参考: https://scikit-survival.readthedocs.io/"
        )


def _make_y_struct(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """
    将 (time, event) 转成 scikit-survival 需要的结构化数组:
        dtype = [('event', bool), ('time', float)]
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
class RandomSurvivalForest:
    """
    Random Survival Forest (RSF) 封装.

    参数基本对齐 scikit-survival 的 RSF:
        - n_estimators: 森林中树的数量
        - max_depth: 每棵树最大深度
        - min_samples_split: 内部节点最小样本数
        - min_samples_leaf: 叶子节点最小样本数
        - max_features: 每次划分考虑的特征数
        - n_jobs: 并行线程数
        - random_state: 随机种子
    """

    n_estimators: int = 100
    max_depth: Optional[int] = None
    min_samples_split: int = 10
    min_samples_leaf: int = 3
    max_features: str | int | float | None = "sqrt"
    n_jobs: int = -1
    random_state: Optional[int] = None
    oob_score: bool = False

    # 训练后属性
    model_: Optional[_SKRandomSurvivalForest] = field(default=None, init=False, repr=False)
    event_times_: Optional[np.ndarray] = field(default=None, init=False)

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "RandomSurvivalForest":
        """
        训练 RSF 模型.

        参数:
            X: [N, D] 特征矩阵
            time: [N] 生存时间 / 观测时间
            event: [N] 事件指示 (1=发生事件, 0=删失)
        """
        _check_backend()

        X = np.asarray(X, dtype=float)
        y = _make_y_struct(time, event)

        rsf = _SKRandomSurvivalForest(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            oob_score=self.oob_score,
        )
        rsf.fit(X, y)

        self.model_ = rsf

        # ====== 关键修改：兼容不同 sksurv 版本 ======
        if hasattr(rsf, "event_times_"):
            self.event_times_ = np.asarray(rsf.event_times_, dtype=float)

        elif hasattr(rsf, "unique_event_times_"):
            # 某些版本使用 unique_event_times_
            self.event_times_ = np.asarray(rsf.unique_event_times_, dtype=float)

        else:
            # 最后兜底：从 StepFunction 读取时间刻度
            surv_funcs = rsf.predict_survival_function(X[:1])
            fn0 = surv_funcs[0]
            times = getattr(fn0, "x", None)
            if times is None:
                raise AttributeError(
                    "RSF 无 event_times_ / unique_event_times_，"
                    "且无法从 StepFunction 中读取时间刻度。"
                )
            self.event_times_ = np.asarray(times, dtype=float)

        return self

    # ------------------------------------------------------------------
    # 预测接口
    # ------------------------------------------------------------------
    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("RandomSurvivalForest 尚未训练，请先调用 fit().")

    def predict_survival(
        self,
        X: np.ndarray,
        return_times: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """
        预测生存曲线 S(t).

        参数:
            X: [N, D] 特征矩阵
            return_times: 若为 True, 返回 (surv, times)

        返回:
            surv: [N, T] 生存概率矩阵, 每一行是该样本在 event_times_ 上的 S(t)
            times: [T] 对应的时间刻度 (仅当 return_times=True 时)
        """
        self._check_fitted()

        X = np.asarray(X, dtype=float)
        surv_funcs = self.model_.predict_survival_function(X)

        # sksurv 返回的是 list[StepFunction]，我们统一采样到 self.event_times_
        times = self.event_times_
        n_samples = X.shape[0]
        n_times = times.shape[0]

        surv = np.zeros((n_samples, n_times), dtype=float)
        for i, fn in enumerate(surv_funcs):
            surv[i, :] = fn(times)

        if return_times:
            return surv, times
        return surv

    def predict_risk(
        self,
        X: np.ndarray,
        t_horizon: Optional[float] = None,
        mode: str = "1-S_T",
    ) -> np.ndarray:
        """
        预测风险评分 (risk score)。

        参数:
            X: [N, D]
            t_horizon:
                - 若为 None: 用整个时间轴上的累计风险 (1 - S(t_end))
                - 若为 float: 在指定时间点 t_horizon 上的 1 - S(t_horizon)
            mode:
                - "1-S_T": risk = 1 - S(t)
                - "neg_S_T": risk = -S(t) (有时用于 C-index)

        返回:
            risk: [N] 风险分数 (数值越大通常表示风险越高 / 越早坏)
        """
        self._check_fitted()

        surv, times = self.predict_survival(X, return_times=True)
        times = np.asarray(times, dtype=float)

        if t_horizon is None:
            # 使用最后一个时间点的生存概率
            S_T = surv[:, -1]
        else:
            # 在最近的时间点上取值
            t_horizon = float(t_horizon)
            idx = np.searchsorted(times, t_horizon, side="right") - 1
            idx = np.clip(idx, 0, len(times) - 1)
            S_T = surv[np.arange(surv.shape[0]), idx]

        if mode == "1-S_T":
            risk = 1.0 - S_T
        elif mode == "neg_S_T":
            risk = -S_T
        else:
            raise ValueError(f"未知的 mode: {mode}, 请选择 '1-S_T' 或 'neg_S_T'")

        return risk

    # ------------------------------------------------------------------
    # 评估: C-index
    # ------------------------------------------------------------------
    def c_index(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        t_horizon: Optional[float] = None,
        mode: str = "1-S_T",
    ) -> Dict[str, Any]:
        """
        计算 C-index (Harrell's C).

        参数:
            X, time, event: 同 fit()
            t_horizon, mode: 同 predict_risk()

        返回:
            dict:
                - c_index: C-index 数值
                - result_raw: 如后端支持，则是 sksurv 返回的完整结果
        """
        if concordance_index_censored is None:
            raise ImportError(
                "计算 C-index 需要 sksurv.metrics.concordance_index_censored，"
                "请确保 scikit-survival 已正确安装。"
            )

        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=bool)
        risk = self.predict_risk(X, t_horizon=t_horizon, mode=mode)

        # 在生存分析语境中, risk 越大代表风险越高/越早坏
        result = concordance_index_censored(event, time, risk)
        c_idx = float(result[0])

        return {
            "c_index": c_idx,
            "result_raw": result,
        }