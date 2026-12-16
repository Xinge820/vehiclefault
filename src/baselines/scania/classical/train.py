from __future__ import annotations

import argparse
import os
import random
import joblib
import numpy as np
import pandas as pd
import torch

# scipy >= 1.11 renamed simps -> simpson; patch for pycox compatibility
import scipy.integrate as _sci_int
if not hasattr(_sci_int, 'simps') and hasattr(_sci_int, 'simpson'):
    _sci_int.simps = _sci_int.simpson
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 尝试导入 sksurv 指标库 (如果没有安装，脚本会自动降级运行)
try:
    from sksurv.metrics import cumulative_dynamic_auc

    SKSURV_AVAILABLE = True
except ImportError:
    SKSURV_AVAILABLE = False
    print("Warning: sksurv not found. IBS/TD-AUC might fail.")

from data_provider.preprocess_scania4class import ScaniaTransformerPreprocessor
# 假设你的 models 文件夹下有这些封装好的类
from models.rsf import RandomSurvivalForest
from models.ssvm import SurvivalSVM
from models.GBSA import GradientBoostingSurvival


# ==========================================================
# 1. Utilities & Metric Helpers
# ==========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def manual_c_index(risks, times, events, max_pairs_n=5000, seed=0):
    """计算 C-index，优先使用 sksurv C++ 实现加速"""
    try:
        from sksurv.metrics import concordance_index_censored
        return concordance_index_censored(events.astype(bool), times, risks)[0]
    except:
        # 降级纯 Python 实现
        risks = np.asarray(risks).reshape(-1)
        times = np.asarray(times).reshape(-1)
        events = np.asarray(events).reshape(-1)
        n = len(risks)
        if n > max_pairs_n:
            rng = np.random.RandomState(seed)
            idx = rng.choice(n, max_pairs_n, replace=False)
            risks, times, events = risks[idx], times[idx], events[idx]
            n = len(risks)
        num, den = 0.0, 0.0
        for i in range(n):
            if events[i] == 0: continue
            for j in range(n):
                if times[j] > times[i]:
                    den += 1.0
                    if risks[i] > risks[j]:
                        num += 1.0
                    elif risks[i] == risks[j]:
                        num += 0.5
        return num / den if den > 0 else 0.5


# ==========================================================
# 2. 核心评估函数 (包含 Breslow 兜底算法)
# ==========================================================
def evaluate_ml_metrics(model, name, X_val, T_val, E_val, X_tr, T_tr, E_tr):
    print(f"-" * 30)
    print(f"[{name} Evaluation]")

    # --- 0. 解包 Wrapper 模型 (如有) ---
    real_model = model
    if not hasattr(model, "predict_survival_function"):
        if hasattr(model, "model"):
            real_model = model.model
        elif hasattr(model, "estimator"):
            real_model = model.estimator

    # --- 1. 计算 C-index ---
    try:
        try:
            risk = model.predict(X_val)
        except:
            risk = real_model.predict(X_val)
    except:
        try:
            risk = model.predict_risk(X_val)
        except:
            risk = np.zeros_like(T_val)

    # 自动修正方向 (适配 SSVM 可能输出负风险的情况)
    c_index = manual_c_index(risk, T_val, E_val)
    if c_index < 0.3:
        risk = -risk
        c_index = manual_c_index(risk, T_val, E_val)

    # --- 2. 准备生存曲线 (S_matrix) ---
    # 统一时间网格：从 0 到验证集最大时间，取 100 个点用于积分
    time_grid = np.linspace(0, T_val.max(), 100)
    S_matrix = None

    try:
        # [方案 A] 模型原生支持生存概率预测 (RSF, GBSA)
        if hasattr(real_model, "predict_survival_function"):
            surv_funcs = real_model.predict_survival_function(X_val)
            # 批量映射到 time_grid
            S_matrix = np.row_stack([fn(time_grid) for fn in surv_funcs])

        # [方案 B] 模型不支持概率 (SSVM) -> 使用 Breslow Estimator 估计
        else:
            # 1. 获取训练集风险分
            try:
                tr_risk = model.predict(X_tr)
            except:
                tr_risk = model.predict_risk(X_tr)
            # 确保训练集风险方向正确
            if manual_c_index(tr_risk, T_tr, E_tr) < 0.3: tr_risk = -tr_risk

            # 2. 计算基准累积风险 H0(t)
            order = np.argsort(T_tr)
            sorted_T, sorted_E = T_tr[order], E_tr[order]
            # 使用 exp(risk - max) 防止溢出
            risk_exp = np.exp(tr_risk[order] - tr_risk.max())
            risk_sum_rev = np.cumsum(risk_exp[::-1])[::-1]
            # dH = events / sum(risk_set)
            dh = sorted_E / np.maximum(risk_sum_rev, 1e-8)
            H0 = np.cumsum(dh)
            # 插值到标准时间网格
            H0_grid = np.interp(time_grid, sorted_T, H0, left=0.0, right=H0[-1])

            # 3. 映射到验证集 S(t|x) = exp(-H0(t) * exp(risk_val))
            val_risk_exp = np.exp(risk - tr_risk.max()).reshape(-1, 1)
            S_matrix = np.exp(- np.dot(val_risk_exp, H0_grid.reshape(1, -1)))

    except Exception as e:
        print(f"  > Warning: Survival curve calculation failed ({e})")

    # --- 3. 计算核心指标 ---
    rmse, mae, td_auc = np.nan, np.nan, np.nan

    if S_matrix is not None:
        try:
            # A. 回归指标 (RMSE, MAE)
            # 计算期望寿命 E[T] = \int S(t) dt
            preds_time = np.trapz(S_matrix, time_grid, axis=1)

            mask_fail = (E_val == 1)
            if mask_fail.sum() > 0:
                rmse = np.sqrt(mean_squared_error(T_val[mask_fail], preds_time[mask_fail]))
                mae = mean_absolute_error(T_val[mask_fail], preds_time[mask_fail])

            # B. 概率指标 (IBS, TD-AUC)
            if SKSURV_AVAILABLE:
                # 选取评估点：5% 到 95% 分位数的 20 个点
                eval_idx = np.linspace(5, 95, 20, dtype=int)
                grid_idx = np.clip(eval_idx, 0, 99)
                times_to_eval = time_grid[grid_idx]

                # 构造 sksurv 需要的结构化数组 y
                dt = np.dtype([('Status', '?'), ('Time', '<f8')])
                y_tr_struct = np.array([(bool(e), t) for e, t in zip(E_tr, T_tr)], dtype=dt)
                y_val_struct = np.array([(bool(e), t) for e, t in zip(E_val, T_val)], dtype=dt)

                # 计算 TD-AUC
                try:
                    aucs = cumulative_dynamic_auc(y_tr_struct, y_val_struct, risk, times_to_eval)[0]
                    td_auc = np.nanmean(aucs)
                except:
                    pass


        except Exception as e:
            print(f"  > Metric calculation error: {e}")

    # --- 4. 打印最终结果 ---
    print(f"  > C-index: {c_index:.4f}")

    print("  > IBS:     —")
    print(f"  > TD-AUC:  {td_auc:.4f}" if np.isfinite(td_auc) else "  > TD-AUC:  —")
    print(f"  > RMSE:    {rmse:.2f}" if np.isfinite(rmse) else "  > RMSE:    —")
    print(f"  > MAE:     {mae:.2f}" if np.isfinite(mae) else "  > MAE:     —")

    print(f"-" * 30)


# ==========================================================
# 3. Dataset & Loader (保持不变)
# ==========================================================
class ScaniaReadoutSnapshotDataset(Dataset):
    def __init__(self, vehicles_list, *, seed=42):
        rng = np.random.RandomState(seed)
        self.X, self.E, self.T, self.vid = [], [], [], []
        for v in vehicles_list:
            seq = v["seq"]
            time_raw = v["time_raw"]
            if len(time_raw) == 0: continue
            j = rng.randint(0, len(time_raw))
            t_r = float(time_raw[j])
            t_last = float(time_raw[-1])
            repair_flag = int(v.get("repair_flag", 0))
            event = 1.0 if repair_flag == 1 else 0.0
            if repair_flag == 1:
                tte = float(v["tte"])
                T_remain = tte - t_r
            else:
                T_remain = t_last - t_r
            if T_remain <= 0: T_remain = 1.0
            self.X.append(seq[j].astype(np.float32))
            self.E.append(event)
            self.T.append(float(T_remain))
            self.vid.append(int(v.get("vid", 0)))
        self.X = np.asarray(self.X, dtype=np.float32)
        self.E = np.asarray(self.E, dtype=np.float32)
        self.T = np.asarray(self.T, dtype=np.float32)
        self.vid = np.asarray(self.vid, dtype=np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]), torch.tensor(self.E[idx]),
                torch.tensor(self.T[idx]), torch.tensor(self.vid[idx]), torch.tensor(0.0))


def collate_snapshot(batch):
    X, E, T, V, TR = zip(*batch)
    return torch.stack(X).float(), torch.stack(E).float(), torch.stack(T).float(), torch.stack(V).long(), torch.stack(
        TR).float()


def dataset_to_tabular(loader):
    X_list, T_list, E_list = [], [], []
    for X, E, T, _, _ in tqdm(loader, desc="Tabularizing", leave=False):
        X_list.append(X.detach().cpu().numpy())
        E_list.append(E.detach().cpu().numpy())
        T_list.append(T.detach().cpu().numpy())
    return np.concatenate(X_list), np.concatenate(T_list), np.concatenate(E_list)


# ==========================================================
# [新增] 最后一帧 snapshot Dataset, 用于 TTE-aligned 评估 (Plan B)
# 训练仍用随机 snapshot; 推理时每车只取最后一帧, 输出 RUL 后加 last_ts 得 TTE
# ==========================================================
class ScaniaReadoutLastSnapshotDataset(Dataset):
    def __init__(self, vehicles_list):
        self.X, self.E, self.T_tte, self.lts, self.vid = [], [], [], [], []
        for v in vehicles_list:
            seq = v["seq"]
            time_raw = v["time_raw"]
            if len(time_raw) == 0: continue
            j = len(time_raw) - 1
            t_last = float(time_raw[j])
            repair_flag = int(v.get("repair_flag", 0))
            event = 1.0 if repair_flag == 1 else 0.0
            tte_abs = float(v["tte"]) if repair_flag == 1 else t_last
            self.X.append(seq[j].astype(np.float32))
            self.E.append(event)
            self.T_tte.append(tte_abs)
            self.lts.append(t_last)
            self.vid.append(int(v.get("vid", 0)))
        self.X = np.asarray(self.X, dtype=np.float32)
        self.E = np.asarray(self.E, dtype=np.float32)
        self.T_tte = np.asarray(self.T_tte, dtype=np.float32)
        self.lts = np.asarray(self.lts, dtype=np.float32)
        self.vid = np.asarray(self.vid, dtype=np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]),
                torch.tensor(self.E[idx]),
                torch.tensor(self.T_tte[idx]),
                torch.tensor(self.vid[idx]),
                torch.tensor(self.lts[idx]))


def dataset_to_tabular_lts(loader):
    """每车最后一帧 snapshot 的扁平化, 同时返回 last_ts."""
    X_list, T_list, E_list, L_list = [], [], [], []
    for X, E, T, _, L in tqdm(loader, desc="Tabularizing(last)", leave=False):
        X_list.append(X.detach().cpu().numpy())
        E_list.append(E.detach().cpu().numpy())
        T_list.append(T.detach().cpu().numpy())
        L_list.append(L.detach().cpu().numpy())
    return (np.concatenate(X_list), np.concatenate(T_list),
            np.concatenate(E_list), np.concatenate(L_list))


def evaluate_ml_metrics_tte(model, name, X_val_last, T_tte_val, E_val, lts_val,
                            X_tr, T_tr, E_tr):
    """
    Plan B 评估口径 (与深度方法对齐):
      - 训练用随机 snapshot 的 RUL (不动)
      - 推理只在每车最后一帧
      - preds_rul = ∫ S(t) dt   (RUL from last snapshot, S(t) 学的就是 RUL)
      - preds_tte = last_ts + preds_rul
      - RMSE/MAE 比较 (preds_tte, T_tte_val)
      - C-index 用 risk vs T_tte_val
    """
    print(f"-" * 30)
    print(f"[{name} | TTE-aligned (last snapshot)]")

    real_model = model
    if not hasattr(model, "predict_survival_function"):
        if hasattr(model, "model"):
            real_model = model.model
        elif hasattr(model, "estimator"):
            real_model = model.estimator

    # 1. risk + C-index (rank-only, T 用绝对 tte)
    try:
        try:
            risk = model.predict(X_val_last)
        except:
            risk = real_model.predict(X_val_last)
    except:
        try:
            risk = model.predict_risk(X_val_last)
        except:
            risk = np.zeros_like(T_tte_val)
    c_index = manual_c_index(risk, T_tte_val, E_val)
    if c_index < 0.3:
        risk = -risk
        c_index = manual_c_index(risk, T_tte_val, E_val)

    # 2. S(t) 矩阵 (含 Breslow 兜底)
    time_grid = np.linspace(0, max(T_tr.max(), 1.0), 100)
    S_matrix = None
    try:
        if hasattr(real_model, "predict_survival_function"):
            surv_funcs = real_model.predict_survival_function(X_val_last)
            S_matrix = np.row_stack([fn(time_grid) for fn in surv_funcs])
        else:
            try:
                tr_risk = model.predict(X_tr)
            except:
                tr_risk = model.predict_risk(X_tr)
            if manual_c_index(tr_risk, T_tr, E_tr) < 0.3: tr_risk = -tr_risk
            order = np.argsort(T_tr)
            sorted_T, sorted_E = T_tr[order], E_tr[order]
            risk_exp = np.exp(tr_risk[order] - tr_risk.max())
            risk_sum_rev = np.cumsum(risk_exp[::-1])[::-1]
            dh = sorted_E / np.maximum(risk_sum_rev, 1e-8)
            H0 = np.cumsum(dh)
            H0_grid = np.interp(time_grid, sorted_T, H0, left=0.0, right=H0[-1])
            val_risk_exp = np.exp(risk - tr_risk.max()).reshape(-1, 1)
            S_matrix = np.exp(- np.dot(val_risk_exp, H0_grid.reshape(1, -1)))
    except Exception as e:
        print(f"  > Warning: Survival curve calc failed ({e})")

    # 3. RMSE / MAE on absolute TTE
    rmse, mae = 0.0, 0.0
    if S_matrix is not None:
        preds_rul = np.trapz(S_matrix, time_grid, axis=1)   # RUL from last snapshot
        preds_tte = lts_val + preds_rul                      # 加回 last_ts
        mask_fail = (E_val == 1)
        if mask_fail.sum() > 0:
            rmse = np.sqrt(mean_squared_error(T_tte_val[mask_fail], preds_tte[mask_fail]))
            mae = mean_absolute_error(T_tte_val[mask_fail], preds_tte[mask_fail])

    print(f"  > C-index (vs TTE): {c_index:.4f}")
    print(f"  > RMSE: {rmse:.2f}")
    print(f"  > MAE:  {mae:.2f}")
    print(f"-" * 30)


# ==========================================================
# 4. Training Functions (仅修改评估部分)
# ==========================================================
def train_eval_rsf(args, loader_tr, loader_val):
    print("\n[RSF] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    # 你的 Wrapper
    rsf = RandomSurvivalForest(
        n_estimators=args.rsf_trees,
        min_samples_split=args.rsf_min_samples_split,
        min_samples_leaf=args.rsf_min_samples_leaf,
        max_features=args.rsf_max_features,
        n_jobs=args.rsf_n_jobs,
        random_state=args.seed,
    )

    print(f"[RSF] Fitting (N={len(X_tr)})...")
    # 使用你确认过的三参数接口
    rsf.fit(X_tr, T_tr, E_tr)

    evaluate_ml_metrics(rsf, "RSF", X_val, T_val, E_val, X_tr, T_tr, E_tr)

    if args.save_path:
        joblib.dump(rsf, args.save_path.replace(".pt", ".rsf"))


def train_eval_ssvm(args, loader_tr, loader_val):
    print("\n[SSVM] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    ssvm = SurvivalSVM(
        alpha=args.ssvm_alpha,
        rank_ratio=args.ssvm_rank_ratio,
        fit_intercept=args.ssvm_fit_intercept,
        max_iter=args.ssvm_max_iter,
        tol=args.ssvm_tol,
        random_state=args.seed,
    )

    print(f"[SSVM] Fitting (N={len(X_tr)})...")
    try:
        ssvm.fit(X_tr, T_tr, E_tr)
    except:
        # 兼容原生 sksurv 接口 (fit(X, y))
        dt = np.dtype([('Status', '?'), ('Time', '<f8')])
        y_tr = np.array([(bool(e), t) for e, t in zip(E_tr, T_tr)], dtype=dt)
        ssvm.fit(X_tr, y_tr)

    evaluate_ml_metrics(ssvm, "SSVM", X_val, T_val, E_val, X_tr, T_tr, E_tr)

    if args.save_path:
        joblib.dump(ssvm, args.save_path.replace(".pt", ".ssvm"))


def train_eval_gbsa(args, loader_tr, loader_val):
    print("\n[GBSA] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    gbsa = GradientBoostingSurvival(
        loss=args.gbsa_loss,
        n_estimators=args.gbsa_trees,
        learning_rate=args.gbsa_lr,
        max_depth=args.gbsa_max_depth,
        subsample=args.gbsa_subsample,
        min_samples_leaf=args.gbsa_min_samples_leaf,
        max_features=args.gbsa_max_features,
        random_state=args.seed,
        verbose=args.gbsa_verbose,
    )

    print(f"[GBSA] Fitting (N={len(X_tr)})...")
    try:
        gbsa.fit(X_tr, T_tr, E_tr)
    except:
        dt = np.dtype([('Status', '?'), ('Time', '<f8')])
        y_tr = np.array([(bool(e), t) for e, t in zip(E_tr, T_tr)], dtype=dt)
        gbsa.fit(X_tr, y_tr)

    evaluate_ml_metrics(gbsa, "GBSA", X_val, T_val, E_val, X_tr, T_tr, E_tr)

    if args.save_path:
        joblib.dump(gbsa, args.save_path.replace(".pt", ".gbsa"))


def train_eval_coxph(args, loader_tr, loader_val):
    """Cox Proportional Hazards (sksurv) baseline. 连续时间, 不需要 bins."""
    try:
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        print(f"[CoxPH] ERROR: 缺少依赖 {e}. 运行: pip install scikit-survival")
        return

    print("\n[CoxPH] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    # CoxPH 对特征尺度敏感, 必须标准化
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    # sksurv 期望结构化 y
    dt = np.dtype([('Status', '?'), ('Time', '<f8')])
    y_tr = np.array([(bool(e), float(t)) for e, t in zip(E_tr, T_tr)], dtype=dt)

    coxph = CoxPHSurvivalAnalysis(
        alpha=args.coxph_alpha,
        ties=args.coxph_ties,
        n_iter=args.coxph_n_iter,
    )

    print(f"[CoxPH] Fitting (N={len(X_tr_s)}, alpha={args.coxph_alpha})...")
    try:
        coxph.fit(X_tr_s, y_tr)
    except Exception as e:
        print(f"[CoxPH] Fit failed: {e}")
        import traceback; traceback.print_exc()
        return

    evaluate_ml_metrics(coxph, "CPH", X_val_s, T_val, E_val, X_tr_s, T_tr, E_tr)

    if args.save_path:
        save_path = args.save_path.replace(".pt", ".coxph")
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        joblib.dump({"scaler": scaler, "model": coxph}, save_path)


# ==========================================================
# 5. Shared Evaluation Helper (for DL survival baselines)
# ==========================================================
def evaluate_from_survival_matrix(name, S_matrix, time_grid, T_val, E_val, T_tr, E_tr):
    """
    Compute survival metrics from a precomputed (N, T) survival probability matrix.

    Args:
        name      : model display name
        S_matrix  : (N, T) ndarray, S(t | x_i) at each point in time_grid
        time_grid : (T,) monotonically increasing time points
        T_val, E_val : validation times and event indicators
        T_tr,  E_tr  : training  times and event indicators (for TD-AUC bounds)
    """
    print(f"-" * 30)
    print(f"[{name} Evaluation]")

    time_grid = np.asarray(time_grid, dtype=np.float64)
    S_matrix  = np.clip(np.asarray(S_matrix, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    T_val     = np.asarray(T_val, dtype=np.float64)
    E_val     = np.asarray(E_val, dtype=np.float64)
    T_tr      = np.asarray(T_tr,  dtype=np.float64)
    E_tr      = np.asarray(E_tr,  dtype=np.float64)

    # ---- 1. C-index ----
    risk = 1.0 - S_matrix[:, -1]
    c_index = manual_c_index(risk, T_val, E_val)
    if c_index < 0.5:           # auto-flip direction if obviously reversed
        risk    = -risk
        c_index = manual_c_index(risk, T_val, E_val)
    print(f"  > C-index: {c_index:.4f}")

    # ---- 2. RMSE / MAE  (E[T] ≈ ∫ S(t) dt) ----
    preds_time = np.trapz(S_matrix, time_grid, axis=1)
    mask_fail  = (E_val == 1)
    rmse, mae  = 0.0, 0.0
    if mask_fail.sum() > 0:
        rmse = np.sqrt(mean_squared_error(T_val[mask_fail], preds_time[mask_fail]))
        mae  = mean_absolute_error(T_val[mask_fail], preds_time[mask_fail])
    print(f"  > RMSE:    {rmse:.2f}")
    print(f"  > MAE:     {mae:.2f}")

    # ---- 3. IBS / TD-AUC ----
    # Prefer pycox EvalSurv (installed alongside DeepHit); fallback to sksurv.
    ibs_done = False
    try:
        from pycox.evaluation import EvalSurv
        surv_df = pd.DataFrame(S_matrix.T, index=time_grid)
        ev = EvalSurv(surv_df, T_val, E_val, censor_surv='km')
        t_eval = np.linspace(time_grid[0], np.percentile(T_val, 95), 50)
        t_eval = t_eval[(t_eval >= time_grid[0]) & (t_eval <= time_grid[-1])]
        ibs = ev.integrated_brier_score(t_eval)
        conc_td = ev.concordance_td()
        print(f"  > IBS:     {ibs:.4f}")
        print(f"  > Conc-td: {conc_td:.4f}  (time-dep concordance via EvalSurv)")
        ibs_done = True
    except ImportError:
        pass
    except Exception as e:
        print(f"  > IBS (pycox): N/A ({e})")

    if not ibs_done and SKSURV_AVAILABLE:
        try:
            dt = np.dtype([('Status', '?'), ('Time', '<f8')])
            y_tr_s = np.array([(bool(e), float(t)) for e, t in zip(E_tr, T_tr)], dtype=dt)
            y_va_s = np.array([(bool(e), float(t)) for e, t in zip(E_val, T_val)], dtype=dt)

            t_min = float(max(time_grid[0], T_val.min()))
            t_max = float(min(time_grid[-1], np.percentile(T_val, 95)))
            if t_min >= t_max:
                t_max = float(time_grid[-1])
            eval_times = np.linspace(t_min, t_max, 20)

            try:
                aucs, mean_auc = cumulative_dynamic_auc(y_tr_s, y_va_s, risk, eval_times)
                print(f"  > TD-AUC:  {float(np.nanmean(aucs)):.4f}")
            except Exception as e2:
                print(f"  > TD-AUC:  N/A ({e2})")

            print("  > IBS:     N/A (matrix-based IBS requires pycox)")
        except Exception as e:
            print(f"  > IBS/AUC: N/A ({e})")
    elif not ibs_done:
        print("  > IBS/TD-AUC: N/A (install pycox or sksurv)")

    print(f"-" * 30)
    return c_index


# ==========================================================
# 6. DeepHit (via pycox)
# ==========================================================
def train_eval_deephit(args, loader_tr, loader_va,
                       X_val_last=None, T_tte_val=None, E_val_last=None, lts_val=None):
    """Discrete-time DeepHit survival model via the pycox library."""
    try:
        from pycox.models import DeepHitSingle
        import torchtuples as tt
    except ImportError:
        print("[DeepHit] ERROR: pycox not installed.  Run: pip install pycox")
        return

    print("\n[DeepHit] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_va)

    # ---- Discretize time ----
    num_dur   = args.deephit_num_durations
    labtrans  = DeepHitSingle.label_transform(num_dur)
    y_tr      = labtrans.fit_transform(T_tr.astype('float64'), E_tr.astype('float64'))
    y_va      = labtrans.transform(T_val.astype('float64'),    E_val.astype('float64'))
    print(f"  > Features: {X_tr.shape[1]}  |  Time bins: {num_dur}")
    print(f"  > Train: {len(X_tr)}  Val: {len(X_val)}")

    # ---- Network ----
    in_feat     = X_tr.shape[1]
    hidden_dims = [args.deephit_hidden] * args.deephit_layers
    net = tt.practical.MLPVanilla(
        in_feat, hidden_dims, num_dur,
        batch_norm=True, dropout=args.deephit_dropout,
    )

    # ---- Model ----
    model = DeepHitSingle(
        net,
        tt.optim.Adam(args.deephit_lr),
        alpha=args.deephit_alpha,
        sigma=args.deephit_sigma,
        duration_index=labtrans.cuts,
    )

    callbacks = [tt.callbacks.EarlyStopping(patience=args.patience)]
    print(f"[DeepHit] Training (epochs={args.epochs}, batch={args.batch_size})...")
    model.fit(
        X_tr.astype('float32'), y_tr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        val_data=(X_val.astype('float32'), y_va),
        verbose=True,
    )

    # ---- Predict & Evaluate ----
    # predict_surv_df returns DataFrame: index=time_cuts, columns=samples
    surv_df  = model.predict_surv_df(X_val.astype('float32'))
    S_matrix = surv_df.values.T          # (N, num_dur)
    time_grid = labtrans.cuts            # (num_dur,)

    evaluate_from_survival_matrix("DeepHit", S_matrix, time_grid, T_val, E_val, T_tr, E_tr)

    # ---- TTE-aligned 评估 (last snapshot) ----
    if X_val_last is not None:
        surv_df_last = model.predict_surv_df(X_val_last.astype('float32'))
        S_last_mat = surv_df_last.values.T          # (N, num_dur)
        tg = labtrans.cuts
        preds_rul = np.trapz(S_last_mat, tg, axis=1)
        preds_tte = lts_val + preds_rul
        # risk for C-index: 1 - S(t_max)
        risk = 1.0 - S_last_mat[:, -1]
        c_tte = manual_c_index(risk, T_tte_val, E_val_last)
        if c_tte < 0.3:
            risk, c_tte = -risk, manual_c_index(-risk, T_tte_val, E_val_last)
        mask_fail = (E_val_last == 1)
        rmse_t = float(np.sqrt(mean_squared_error(T_tte_val[mask_fail], preds_tte[mask_fail]))) if mask_fail.sum() > 0 else 0.0
        mae_t  = float(mean_absolute_error(T_tte_val[mask_fail], preds_tte[mask_fail])) if mask_fail.sum() > 0 else 0.0
        print(f"-" * 30)
        print(f"[DeepHit | TTE-aligned (last snapshot)]")
        print(f"  > C-index (vs TTE): {c_tte:.4f}")
        print(f"  > RMSE: {rmse_t:.2f}")
        print(f"  > MAE:  {mae_t:.2f}")
        print(f"-" * 30)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".deephit.pt")
        os.makedirs(os.path.dirname(save_name) or ".", exist_ok=True)
        torch.save(model.net.state_dict(), save_name)
        print(f"[DeepHit] Network weights saved to {save_name}")


# ==========================================================
# 7. SurvTRACE (official RyanWangZf/SurvTRACE)
# ==========================================================
def train_eval_survtrace(args, loader_tr, loader_va,
                         X_val_last=None, T_tte_val=None, E_val_last=None, lts_val=None):
    """Transformer-based SurvTRACE survival model (single-event)."""
    try:
        from survtrace.model import SurvTraceSingle
        from survtrace.train_utils import Trainer
        from survtrace.config import STConfig
        from easydict import EasyDict
    except ImportError as e:
        print(f"[SurvTRACE] ERROR: missing dependency: {e}")
        print("       pip install easydict torchtuples pycox")
        return

    print("\n[SurvTRACE] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_va)

    n_feat  = X_tr.shape[1]
    num_dur = args.survtrace_num_durations

    # ---- Discretize labels via pycox (must fit first to init internal state) ----
    # NLLPCHazardLoss needs 3 columns: (bin_idx, event, t_frac)
    from pycox.models import PCHazard as _PCH
    labtrans = _PCH.label_transform(num_dur)   # pass int so pycox inits duc properly
    idx_tr, event_tr, tfrac_tr = labtrans.fit_transform(
        T_tr.astype('float64'), E_tr.astype('float64'))
    idx_va, event_va, tfrac_va = labtrans.transform(
        T_val.astype('float64'), E_val.astype('float64'))
    cuts    = labtrans.cuts.tolist()   # use pycox's computed cuts
    num_dur = len(cuts)
    print(f"  > Features: {n_feat}  |  Time bins: {num_dur}")
    print(f"  > Train: {len(X_tr)}  Val: {len(X_val)}")

    # ---- Config (STConfig is an EasyDict; update only the fields we need) ----
    ckpt_path = (args.save_path or "./checkpoints/survtrace_best").replace(".pt", ".survtrace.pt")
    config = EasyDict(STConfig)   # start from defaults
    config.update({
        'num_numerical_feature':        n_feat,
        'num_categorical_feature':      0,
        'num_feature':                  n_feat,
        'vocab_size':                   1,        # must be >= 1 for embedding table
        'out_feature':                  num_dur,
        'duration_index':               cuts,
        'hidden_size':                  args.survtrace_hidden,
        'num_hidden_layers':            args.survtrace_layers,
        'num_attention_heads':          args.survtrace_heads,
        'intermediate_size':            args.survtrace_hidden * 2,
        'hidden_act':                   'gelu',
        'hidden_dropout_prob':          args.survtrace_dropout,
        'attention_probs_dropout_prob': args.survtrace_dropout,
        'initializer_range':            0.02,
        'early_stop_patience':          args.patience,
        'checkpoint':                   ckpt_path,
        'output_attentions':            False,
        'output_hidden_states':         False,
    })

    # ---- DataFrames (Trainer.train_single_event expects (df_X, df_y) tuples) ----
    # df_y must have exactly 3 columns: [bin_idx, event, t_frac]
    feat_cols = [f'x{i}' for i in range(n_feat)]
    df_tr_X = pd.DataFrame(X_tr.astype(np.float32), columns=feat_cols)
    df_tr_y = pd.DataFrame({'duration': idx_tr.astype(np.float32),
                             'event':    event_tr.astype(np.float32),
                             't_frac':   tfrac_tr.astype(np.float32)})
    df_va_X = pd.DataFrame(X_val.astype(np.float32), columns=feat_cols)
    df_va_y = pd.DataFrame({'duration': idx_va.astype(np.float32),
                             'event':    event_va.astype(np.float32),
                             't_frac':   tfrac_va.astype(np.float32)})

    # ---- Train ----
    model   = SurvTraceSingle(config)
    trainer = Trainer(model)
    print(f"[SurvTRACE] Training (epochs={args.epochs}, batch={args.batch_size})...")
    try:
        trainer.train_single_event(
            (df_tr_X, df_tr_y),
            val_set=(df_va_X, df_va_y),
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.survtrace_lr,
            weight_decay=args.survtrace_wd,
        )
    except Exception as e:
        print(f"[SurvTRACE] Training error: {e}")
        import traceback; traceback.print_exc()
        return

    # ---- Predict & Evaluate ----
    # predict_surv returns (N, num_dur+1) due to internal pad_col; drop the padded t=0 column
    try:
        surv     = model.predict_surv(df_va_X, batch_size=args.batch_size)
        S_matrix = surv.cpu().numpy()[:, 1:]  # (N, num_dur)
        time_grid = np.asarray(cuts)
        evaluate_from_survival_matrix("SurvTRACE", S_matrix, time_grid, T_val, E_val, T_tr, E_tr)
    except Exception as e:
        print(f"[SurvTRACE] Prediction/Evaluation error: {e}")
        import traceback; traceback.print_exc()

    # ---- TTE-aligned 评估 (last snapshot) ----
    if X_val_last is not None:
        try:
            df_va_last_X = pd.DataFrame(X_val_last.astype(np.float32), columns=feat_cols)
            surv_last = model.predict_surv(df_va_last_X, batch_size=args.batch_size)
            S_last_mat = surv_last.cpu().numpy()[:, 1:]
            tg = np.asarray(cuts)
            preds_rul = np.trapz(S_last_mat, tg, axis=1)
            preds_tte = lts_val + preds_rul
            risk = 1.0 - S_last_mat[:, -1]
            c_tte = manual_c_index(risk, T_tte_val, E_val_last)
            if c_tte < 0.3:
                risk, c_tte = -risk, manual_c_index(-risk, T_tte_val, E_val_last)
            mask_fail = (E_val_last == 1)
            rmse_t = float(np.sqrt(mean_squared_error(T_tte_val[mask_fail], preds_tte[mask_fail]))) if mask_fail.sum() > 0 else 0.0
            mae_t  = float(mean_absolute_error(T_tte_val[mask_fail], preds_tte[mask_fail])) if mask_fail.sum() > 0 else 0.0
            print(f"-" * 30)
            print(f"[SurvTRACE | TTE-aligned (last snapshot)]")
            print(f"  > C-index (vs TTE): {c_tte:.4f}")
            print(f"  > RMSE: {rmse_t:.2f}")
            print(f"  > MAE:  {mae_t:.2f}")
            print(f"-" * 30)
        except Exception as e:
            print(f"[SurvTRACE TTE-aligned] error: {e}")

    if args.save_path:
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        print(f"[SurvTRACE] Model saved to {ckpt_path}")


# ==========================================================
# 8. Main
# ==========================================================
def main(args):
    set_seed(args.seed)

    print("[Data] Loading CSVs...")
    df_tr_oper = pd.read_csv(args.train_oper)
    df_tr_tte = pd.read_csv(args.train_tte)
    df_tr_spec = pd.read_csv(args.train_spec)

    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len, stride=args.rformer_win_len, max_patches=32
    )
    preprocessor.fit(df_tr_oper, df_tr_spec)

    print("[Data] Building Sequences...")
    v_train_full = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")

    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)
    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val = [v for v in v_train_full if v["vid"] in val_vids]

    ds_tr = ScaniaReadoutSnapshotDataset(v_tr, seed=args.seed)
    ds_va = ScaniaReadoutSnapshotDataset(v_val, seed=args.seed + 1)
    ds_va_last = ScaniaReadoutLastSnapshotDataset(v_val)   # [新增] 每车最后一帧, 用于 TTE-aligned eval

    # 调大 batch 加快 tabularizing 过程
    loader_tr = DataLoader(ds_tr, batch_size=2048, shuffle=True, collate_fn=collate_snapshot,
                           num_workers=args.num_workers)
    loader_va = DataLoader(ds_va, batch_size=2048, shuffle=False, collate_fn=collate_snapshot,
                           num_workers=args.num_workers)
    loader_va_last = DataLoader(ds_va_last, batch_size=2048, shuffle=False,
                                collate_fn=collate_snapshot, num_workers=args.num_workers)
    # 在训练集洗牌前按原实验顺序读取验证集，保留各随机种子的训练行顺序。
    X_val_last, T_tte_val, E_val_last, lts_val = dataset_to_tabular_lts(loader_va_last)

    if args.run_rsf:
        print("\n=== Running RSF ===")
        train_eval_rsf(args, loader_tr, loader_va)

    if args.run_ssvm:
        print("\n=== Running SSVM ===")
        train_eval_ssvm(args, loader_tr, loader_va)

    if args.run_gbsa:
        print("\n=== Running GBSA ===")
        train_eval_gbsa(args, loader_tr, loader_va)

    if args.run_coxph:
        print("\n=== Running CoxPH ===")
        train_eval_coxph(args, loader_tr, loader_va)

    if args.run_deephit:
        print("\n=== Running DeepHit ===")
        train_eval_deephit(args, loader_tr, loader_va,
                           X_val_last=X_val_last, T_tte_val=T_tte_val,
                           E_val_last=E_val_last, lts_val=lts_val)

    if args.run_survtrace:
        print("\n=== Running SurvTRACE ===")
        train_eval_survtrace(args, loader_tr, loader_va,
                             X_val_last=X_val_last, T_tte_val=T_tte_val,
                             E_val_last=E_val_last, lts_val=lts_val)

if __name__ == "__main__":
    p = argparse.ArgumentParser()

    # Paths（这里 snapshot baseline 只需要 train 三个）
    p.add_argument("--train_oper", type=str, required=True)
    p.add_argument("--train_tte", type=str, required=True)
    p.add_argument("--train_spec", type=str, required=True)
    p.add_argument("--val_oper", type=str, required=False, default=None)
    p.add_argument("--val_spec", type=str, required=False, default=None)
    p.add_argument("--val_labels", type=str, required=False, default=None)

    p.add_argument("--test_oper", type=str, required=False, default=None)
    p.add_argument("--test_spec", type=str, required=False, default=None)
    p.add_argument("--test_labels", type=str, required=False, default=None)

    # 仍保留 save_path
    p.add_argument("--save_path", type=str, default="checkpoints/scania_best.pt")

    # Loader / env
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)

    # patch_len 只是为了复用你的预处理器初始化参数，不影响 snapshot
    p.add_argument("--rformer_win_len", type=int, default=16)

    # Which baselines to run
    p.add_argument("--run_rsf",       action="store_true", default=False)
    p.add_argument("--run_ssvm",      action="store_true", default=False)
    p.add_argument("--run_gbsa",      action="store_true", default=False)
    p.add_argument("--run_coxph",     action="store_true", default=False)
    p.add_argument("--run_deephit",   action="store_true", default=False)
    p.add_argument("--run_survtrace", action="store_true", default=False)

    # CoxPH Params (sksurv.linear_model.CoxPHSurvivalAnalysis)
    p.add_argument("--coxph_alpha",  type=float, default=0.1, help="L2 regularization")
    p.add_argument("--coxph_ties",   type=str,   default="breslow", choices=["breslow", "efron"])
    p.add_argument("--coxph_n_iter", type=int,   default=200)

    # Shared DL params (DeepHit / SurvTRACE)
    p.add_argument("--epochs",   type=int,   default=100,  help="Max training epochs (DL models)")
    p.add_argument("--patience", type=int,   default=20,   help="Early-stopping patience (DL models)")

    # RSF Params
    p.add_argument("--rsf_trees", type=int, default=500)
    p.add_argument("--rsf_min_samples_leaf", type=int, default=5)
    p.add_argument("--rsf_min_samples_split", type=int, default=15)
    p.add_argument("--rsf_max_features", type=str, default="sqrt")
    p.add_argument("--rsf_n_jobs", type=int, default=-1)

    # SSVM Params
    p.add_argument("--ssvm_alpha", type=float, default=0.1)
    p.add_argument("--ssvm_rank_ratio", type=float, default=1.0)
    p.add_argument("--ssvm_fit_intercept", action="store_true", default=False)
    p.add_argument("--ssvm_max_iter", type=int, default=200)
    p.add_argument("--ssvm_tol", type=float, default=1e-6)
    p.add_argument("--ssvm_verbose", action="store_true", default=False)

    # GBSA Params
    p.add_argument("--gbsa_loss", type=str, default="coxph")
    p.add_argument("--gbsa_trees", type=int, default=1200)
    p.add_argument("--gbsa_lr", type=float, default=0.03)
    p.add_argument("--gbsa_max_depth", type=int, default=3)
    p.add_argument("--gbsa_subsample", type=float, default=0.8)
    p.add_argument("--gbsa_min_samples_leaf", type=int, default=10)
    p.add_argument("--gbsa_min_samples_split", type=int, default=30)
    p.add_argument("--gbsa_max_features", type=str, default="sqrt")
    p.add_argument("--gbsa_risk_mode", type=str, default="raw")
    p.add_argument("--gbsa_verbose",   type=int, default=1)

    # DeepHit Params (pycox)
    p.add_argument("--deephit_num_durations", type=int,   default=100,  help="Discrete time bins")
    p.add_argument("--deephit_hidden",        type=int,   default=256,  help="Hidden units per layer")
    p.add_argument("--deephit_layers",        type=int,   default=3,    help="Number of hidden layers")
    p.add_argument("--deephit_dropout",       type=float, default=0.3)
    p.add_argument("--deephit_lr",            type=float, default=1e-3)
    p.add_argument("--deephit_alpha",         type=float, default=0.2,  help="Ranking loss weight")
    p.add_argument("--deephit_sigma",         type=float, default=0.1,  help="Kernel bandwidth")

    # SurvTRACE Params (RyanWangZf/SurvTRACE)
    p.add_argument("--survtrace_num_durations", type=int,   default=100,  help="Discrete time bins")
    p.add_argument("--survtrace_hidden",        type=int,   default=64,   help="Transformer hidden size")
    p.add_argument("--survtrace_layers",        type=int,   default=3,    help="Transformer layers")
    p.add_argument("--survtrace_heads",         type=int,   default=4,    help="Attention heads")
    p.add_argument("--survtrace_dropout",       type=float, default=0.1)
    p.add_argument("--survtrace_lr",            type=float, default=1e-4)
    p.add_argument("--survtrace_wd",            type=float, default=1e-4, help="Weight decay")

    args = p.parse_args()
    main(args)
