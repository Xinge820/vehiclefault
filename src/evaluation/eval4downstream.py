"""Historical Table 8 and downstream classification replay only.

For revised Scania RUL metrics use scania_revision.rul and the B8 reporter.
This archived decoder must not supply RUL numbers for planned inspections.
"""
from __future__ import annotations
import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from src.scania_split import split_scania_vids
from types import SimpleNamespace
from tqdm import tqdm

# ==========================================================
# 导入本地项目模块
# ==========================================================
from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor, rul_to_class_scalar
from src.model_pooling import ScaniaFaultModel
#from src.model_normal_expert import ScaniaFaultModel



def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stable_vehicle_seed(base_seed: int, vid: int, split_name: str) -> int:
    split_code = sum((i + 1) * ord(ch) for i, ch in enumerate(str(split_name)))
    return (int(base_seed) * 1000003 + int(vid) * 9176 + split_code) % (2 ** 32)


def _landmark_index(v, preprocessor, landmark_mode: str, landmark_seed: int, split_name: str) -> int:
    seq = v["seq"]
    T = int(seq.shape[0])
    if T <= 0 or landmark_mode == "last":
        return max(T - 1, 0)

    min_idx = min(max(int(preprocessor.patch_len) - 1, 0), T - 1)
    max_idx = T - 2 if T >= 2 else T - 1
    if max_idx < min_idx:
        max_idx = T - 1

    rng = np.random.default_rng(
        _stable_vehicle_seed(landmark_seed, int(v.get("vid", 0)), split_name)
    )
    return int(rng.integers(min_idx, max_idx + 1))


def _survival_at_times(S_abs: np.ndarray, bin_time_grid: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(bin_time_grid, query_times, side="right") - 1
    out = np.ones_like(query_times, dtype=np.float64)
    valid = idx >= 0
    idx = np.clip(idx, 0, S_abs.shape[1] - 1)
    rows = np.arange(S_abs.shape[0])
    out[valid] = S_abs[rows[valid], idx[valid]]
    return out


def conditional_residual_survival(
    S_abs: np.ndarray,
    landmark_times: np.ndarray,
    residual_grid: np.ndarray,
    bin_time_grid: np.ndarray,
) -> np.ndarray:
    denom = _survival_at_times(S_abs, bin_time_grid, landmark_times)
    denom = np.maximum(denom, 1e-8)
    out = np.empty((S_abs.shape[0], len(residual_grid)), dtype=np.float64)
    for j, u in enumerate(residual_grid):
        numer = _survival_at_times(S_abs, bin_time_grid, landmark_times + float(u))
        out[:, j] = np.clip(numer / denom, 0.0, 1.0)
    return out


# ==========================================================
# 1. Dataset Classes
# ==========================================================
class ScaniaEvalDataset(Dataset):
    """ 官方评估数据集：用于 5 类分类指标 """

    def __init__(self, vehicles, preprocessor, t_origin):
        self.items = []
        for v in vehicles:
            seq = v["seq"]
            cls_label = int(v["label"][0])
            time_raw = v.get("time_raw", [])

            if len(time_raw) > 0:
                last_ts = float(time_raw[-1]) - float(t_origin)
            else:
                last_ts = float(len(seq))

            last_ts = max(1.0, last_ts)

            X_np, M_np = preprocessor.build_patches(seq)
            self.items.append((
                torch.from_numpy(X_np).float(),
                torch.from_numpy(M_np).long(),
                torch.tensor(last_ts, dtype=torch.float32),
                torch.tensor(cls_label, dtype=torch.long),
            ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class ScaniaInternalSurvDataset(Dataset):
    """ 内部验证数据集：用于生存分析指标 """

    def __init__(
        self,
        vehicles,
        T_max,
        preprocessor,
        t_origin,
        bin_edges,
        landmark_mode: str = "last",
        landmark_seed: int = 42,
        split_name: str = "survival_test",
        label_time: str = "absolute",
    ):
        self.items = []
        self.bin_edges = bin_edges
        self.num_bins = len(bin_edges) - 1
        self.landmark_mode = landmark_mode
        self.label_time = label_time

        for v in vehicles:
            seq = v["seq"]
            repair = int(v.get("repair_flag", 0))
            tte = v.get("tte", None)
            time_raw = v.get("time_raw", [])
            landmark_idx = _landmark_index(v, preprocessor, landmark_mode, landmark_seed, split_name)

            if len(time_raw) > 0:
                landmark_ts = float(time_raw[landmark_idx]) - float(t_origin)
                last_observed = float(time_raw[-1]) - float(t_origin)
            else:
                landmark_ts = float(landmark_idx)
                last_observed = float(len(seq))

            # 对于 Event=1 的样本，tte 通常就是绝对失效时间。
            y_abs = float(tte) - float(t_origin) if tte is not None else last_observed
            y_event = 1 if repair == 1 else 0
            if label_time == "residual":
                y_time = y_abs - landmark_ts if y_event == 1 else last_observed - landmark_ts
            else:
                y_time = y_abs

            y_time = max(1e-5, min(y_time, T_max))

            # 找到真值时间落在哪个 Bin
            time_idx = np.searchsorted(self.bin_edges, y_time, side='right') - 1
            time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

            seq_use = seq if landmark_mode == "last" else seq[: landmark_idx + 1]
            X_np, M_np = preprocessor.build_patches(seq_use)
            self.items.append((
                torch.from_numpy(X_np).float(),
                torch.from_numpy(M_np).long(),
                torch.tensor(time_idx, dtype=torch.long),
                torch.tensor(y_event, dtype=torch.long),
                torch.tensor(y_time, dtype=torch.float32),
                torch.tensor(landmark_ts, dtype=torch.float32),
            ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_eval(batch):
    X, M, last_ts, cls = zip(*batch)
    return torch.stack(X), torch.stack(M), torch.stack(last_ts), torch.stack(cls)


def collate_internal_surv(batch):
    X, M, tidx, ye, yt, lts = zip(*batch)
    return torch.stack(X), torch.stack(M), torch.stack(tidx), torch.stack(ye), torch.stack(yt), torch.stack(lts)


# ==========================================================
# 2. Metrics & Helpers
# ==========================================================
def map_RUL_to_classes(RUL_pred):
    return np.array([rul_to_class_scalar(float(r)) for r in RUL_pred], dtype=np.int64)


def compute_scania_metrics(y_true, y_pred, cost_matrix):
    total_cost = cost_matrix[y_true, y_pred].sum()
    avg_cost = float(total_cost) / len(y_true)
    f1 = f1_score(y_true, y_pred, average="macro")
    return {"avg_cost": avg_cost, "f1_macro": f1, "conf_mat": confusion_matrix(y_true, y_pred)}


def concordance_index_fast(risk, time, event):
    """ 全量计算 C-index，使用 Numpy 向量化加速，Risk 定义为 'Hazard' """
    time = np.asarray(time)
    event = np.asarray(event)
    risk = np.asarray(risk)

    ix = event.astype(bool)
    if ix.sum() == 0: return 0.5

    t_event = time[ix]
    r_event = risk[ix]

    valid_pairs = time.reshape(1, -1) > t_event.reshape(-1, 1)
    den = valid_pairs.sum()
    if den == 0: return 0.5

    risk_diff = r_event.reshape(-1, 1) - risk.reshape(1, -1)

    concordant = ((risk_diff > 0) & valid_pairs).sum()
    ties = ((risk_diff == 0) & valid_pairs).sum()

    return (concordant + 0.5 * ties) / den


def _km_fit(times, events):
    order = np.argsort(times)
    t, e = times[order], events[order]
    uniq = np.unique(t)
    surv = []
    s = 1.0
    for ut in uniq:
        at_risk = (t >= ut).sum()
        if at_risk > 0: s *= (1.0 - ((t == ut) & (e == 1)).sum() / at_risk)
        surv.append(s)
    return uniq, np.asarray(surv, dtype=np.float64)


def _km_surv_at(uniq_t, surv, query_t):
    idx = np.searchsorted(uniq_t, query_t, side="right") - 1
    out = np.ones_like(query_t, dtype=np.float64)
    mask = idx >= 0
    out[mask] = surv[idx[mask]]
    return out


def integrated_brier_score(S_pred, y_time, y_event, eval_times, bin_time_grid):
    try:
        uniq_c, G = _km_fit(y_time, 1 - y_event)
        bs_list = []
        for t in eval_times:
            idx = max(0, min(int(np.searchsorted(bin_time_grid, t, side="right") - 1), S_pred.shape[1] - 1))
            S_t = S_pred[:, idx]
            y_it = (y_time > t).astype(float)

            G_T = _km_surv_at(uniq_c, G, y_time)
            G_t = _km_surv_at(uniq_c, G, np.array([t]))[0]

            w = np.zeros_like(y_time)
            denom_case = np.maximum(G_T, 1e-8)
            denom_control = np.maximum(G_t, 1e-8)

            mask_case = (y_time <= t) & (y_event == 1)
            mask_control = (y_time > t)

            w[mask_case] = 1.0 / denom_case[mask_case]
            w[mask_control] = 1.0 / denom_control

            if w.sum() > 0:
                bs_list.append(np.average((y_it - S_t) ** 2, weights=w))
        return float(np.nanmean(bs_list)) if bs_list else 0.0
    except Exception:
        return 0.0


def time_dependent_auc(S_pred, y_time, y_event, eval_times, bin_time_grid):
    try:
        uniq_c, G = _km_fit(y_time, 1 - y_event)
        aucs = []
        for t in eval_times:
            is_case = (y_time <= t) & (y_event == 1)
            is_control = (y_time > t)
            if is_case.sum() == 0 or is_control.sum() == 0: continue

            idx = max(0, min(int(np.searchsorted(bin_time_grid, t, side="right") - 1), S_pred.shape[1] - 1))
            score = 1.0 - S_pred[:, idx]

            G_T = _km_surv_at(uniq_c, G, y_time)
            G_t = _km_surv_at(uniq_c, G, np.array([t]))[0]
            w = np.zeros_like(y_time)
            w[is_case] = 1 / np.maximum(G_T[is_case], 1e-8)
            w[is_control] = 1 / np.maximum(G_t, 1e-8)

            try:
                sub_w = w[is_case | is_control]
                sub_y = is_case.astype(int)[is_case | is_control]
                sub_s = score[is_case | is_control]
                aucs.append(roc_auc_score(sub_y, sub_s, sample_weight=sub_w))
            except:
                pass
        return np.array(aucs)
    except:
        return np.array([0.5])


# ==========================================================
# 3. Prediction & Evaluation Logic (Revised)
# ==========================================================
# ==========================================================
# 3. Prediction & Evaluation Logic (Revised - Absolute Time)
# ==========================================================
@torch.no_grad()
def predict_and_eval(model, loader, device, bin_edges, is_internal=False):
    model.eval()

    # 准备时间轴中心点 (Bin Centers)
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float().view(1, -1)

    T_max = float(bin_edges[-1])

    res = {"risk": [], "rul_pred": [], "tte_pred": [], "true_val": [], "event": [],
           "alpha": [], "router": [], "S": [], "lts": []}

    for batch in tqdm(loader, desc="Inferring", leave=False):
        if is_internal:
            xb, maskb, _, y_e, y_t, last_ts = [b.to(device) for b in batch]
        else:
            xb, maskb, last_ts, y_true = [b.to(device) for b in batch]

        out = model(xb, padding_mask=maskb, raw_x=xb)

        # -----------------------------------------------------
        # 1. Survival Probability Logic
        # -----------------------------------------------------
        # 计算 Hazard Rate
        h = torch.sigmoid(out["hazard_logits"]).clamp(1e-7, 1 - 1e-7)
        # 计算 Survival Function S(t)
        S = torch.cumprod(1 - h, dim=1)
        # 补全 t=0 处的概率为 1
        S_prev = torch.cat([torch.ones(h.size(0), 1, device=device), S[:, :-1]], dim=1)
        # 计算 PMF: P(T=t) = P(T>=t) * h(t)
        pmf_raw = h * S_prev  # 未归一化
        pmf = pmf_raw / (pmf_raw.sum(1, keepdim=True) + 1e-8)
        projected_life = (pmf * bin_centers).sum(dim=1)
        rul_pred = torch.clamp(projected_life - last_ts.view(-1), min=0.0)

        # -----------------------------------------------------
        # 3. Risk Score Logic
        # -----------------------------------------------------
        # C-index 依然基于“预期总寿命”。
        # 寿命越短，风险越高。
        risk_score = -projected_life

        # -----------------------------------------------------
        # 4. Store Results
        # -----------------------------------------------------
        res["rul_pred"].append(rul_pred.cpu().numpy())
        res["tte_pred"].append(projected_life.cpu().numpy())
        res["risk"].append(risk_score.cpu().numpy())

        if "alpha" in out: res["alpha"].extend(out["alpha"].view(-1).cpu().numpy())
        if "top1" in out: res["router"].extend(out["top1"].cpu().numpy())

        if is_internal:
            res["true_val"].append(y_t.cpu().numpy())
            res["event"].append(y_e.cpu().numpy())
            res["S"].append(S.cpu().numpy())
            res["lts"].append(last_ts.cpu().numpy())
        else:
            res["true_val"].append(y_true.cpu().numpy())

    # 合并结果
    if is_internal:
        S_pred = np.concatenate(res["S"], axis=0)
        y_time = np.concatenate(res["true_val"], axis=0)
        y_event = np.concatenate(res["event"], axis=0)
        risk = np.concatenate(res["risk"], axis=0)
        rul_pred = np.concatenate(res["rul_pred"], axis=0)
        tte_pred = np.concatenate(res["tte_pred"], axis=0)
        last_ts = np.concatenate(res["lts"], axis=0)
        label_time = getattr(loader.dataset, "label_time", "absolute")

        if label_time == "residual":
            bin_grid_abs = bin_edges[1:].astype(np.float64)
            S_pred = conditional_residual_survival(
                S_pred.astype(np.float64),
                last_ts.astype(np.float64),
                bin_grid_abs,
                bin_grid_abs,
            )
            centers_np = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).astype(np.float64)
            S_prev = np.concatenate([np.ones((S_pred.shape[0], 1)), S_pred[:, :-1]], axis=1)
            pmf = np.clip(S_prev - S_pred, 0.0, 1.0)
            pmf_A = pmf / (pmf.sum(axis=1, keepdims=True) + 1e-8)
            tte_pred = (pmf_A * centers_np.reshape(1, -1)).sum(axis=1)
            rul_pred = tte_pred.copy()
            risk = -rul_pred

        # Metrics
        metric_t_max = T_max
        if label_time == "residual" and len(y_time) > 0:
            metric_t_max = min(T_max, max(float(np.nanmax(y_time)), 1.0))
        eval_t = np.linspace(metric_t_max / 20.0, metric_t_max * 0.9, 20)
        bin_grid = bin_edges[1:]

        # 1. C-index
        c_index = concordance_index_fast(risk, y_time, y_event)

        # 2. IBS & AUC
        ibs = integrated_brier_score(S_pred, y_time, y_event, eval_t, bin_grid)
        td_aucs = time_dependent_auc(S_pred, y_time, y_event, eval_t, bin_grid)

        # 3. RMSE/MAE on absolute lifetime tte (统一为 run_scania_update.py 口径)
        # 真值: y_time = tte (从 0 起的总寿命); 预测: tte_pred = E[T]
        mask = (y_event == 1)

        if mask.sum() > 0:
            rul_true = y_time if label_time == "residual" else np.maximum(y_time - last_ts, 0.0)
            rmse_A = np.sqrt(mean_squared_error(y_time[mask], tte_pred[mask]))
            mae_A  = mean_absolute_error(y_time[mask], tte_pred[mask])
            rul_rmse_A = np.sqrt(mean_squared_error(rul_true[mask], rul_pred[mask]))
            rul_mae_A  = mean_absolute_error(rul_true[mask], rul_pred[mask])
        else:
            rmse_A = mae_A = rul_rmse_A = rul_mae_A = 0.0
        rmse, mae, rul_rmse, rul_mae = rmse_A, mae_A, rul_rmse_A, rul_mae_A  # 兼容旧字段

        return {
            "c_index": c_index, "ibs": ibs, "td_auc": np.nanmean(td_aucs),
            "tte_rmse": rmse, "tte_mae": mae,
            "tte_rmse_A": rmse_A, "tte_mae_A": mae_A,
            "rul_rmse_A": rul_rmse_A, "rul_mae_A": rul_mae_A,
            "_anchor_": "splitline",
            "rul_rmse": rul_rmse, "rul_mae": rul_mae,
            "alpha": res["alpha"], "router": res["router"]
        }
    else:
        return {
            "rul": np.concatenate(res["rul_pred"], axis=0),
            "true": np.concatenate(res["true_val"], axis=0),
            "alpha": res["alpha"], "router": res["router"]
        }

# ==========================================================
# 4. Main Process
# ==========================================================
def main(args):
    set_seed(args.seed)
    device = torch.device(args.device)

    print(f"[Preproc] Loading state from {args.preproc_state}...")
    try:
        state = torch.load(args.preproc_state, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"Error loading state: {e}")
        raise e

    # 分箱边界处理
    bin_edges = state.get("bin_edges", state.get("global_bin_edges", None))

    # 预处理器初始化
    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len, stride=args.rformer_win_len,
        max_patches=args.train_max_windows
    )

    if "diff_scaler" in state:
        preprocessor.diff_scaler = state["diff_scaler"]
    elif "scaler" in state:
        preprocessor.diff_scaler = state["scaler"]
    elif "diff_scaler_mean" in state:
        preprocessor.diff_scaler.mean_ = state["diff_scaler_mean"]
        preprocessor.diff_scaler.scale_ = state["diff_scaler_scale"]
    else:
        found = False
        for k in state.keys():
            if "scaler" in k:
                preprocessor.diff_scaler = state[k]
                found = True
                break
        if not found:
            raise KeyError("Scaler not found in state dict.")

    preprocessor.spec_vocab = state.get("spec_vocab", None)
    if preprocessor.spec_vocab:
        preprocessor.spec_num_classes = {c: len(v) for c, v in preprocessor.spec_vocab.items()}
    else:
        preprocessor.spec_num_classes = {}
    preprocessor.is_fitted = True

    # -----------------------------------------------------
    # Model Init
    # -----------------------------------------------------
    bge_cfg = SimpleNamespace(
        model=args.bge_model, pooling=args.bge_pooling, max_len=args.bge_max_len,
        reprog_heads=args.reprog_heads, reprog_dropout=args.reprog_dropout,
        router_scale=args.router_scale, num_experts=args.num_experts
    )

    input_dim = state.get("input_dim", state.get("real_input_dim", 14))

    cfg = SimpleNamespace(
        task="survival", num_surv_bins=len(bin_edges) - 1,
        patch_len=args.rformer_win_len, input_channels=input_dim,
        d_model=args.rformer_dim, nhead=args.rformer_head, num_layers=args.rformer_layer,
        bge_cfg=bge_cfg, moe_hidden=args.moe_hidden, moe_out=args.moe_out,
        moe_layers=args.moe_layers, moe_dropout=args.moe_dropout,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, num_experts=args.num_experts
    )

    print("[Model] Loading checkpoint...")
    model = ScaniaFaultModel(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    t_origin = 0.0
    COST_MATRIX = np.array([
        [0, 7, 8, 9, 10], [200, 0, 7, 8, 9], [300, 200, 0, 7, 8], [400, 300, 200, 0, 7], [500, 400, 300, 200, 0]
    ])

    # -----------------------------------------------------
    # Official Validation
    # -----------------------------------------------------
    for name, op, sp, lb in [
        ("Official-Val", args.val_oper, args.val_spec, args.val_labels),
        ("Official-Test", args.test_oper, args.test_spec, args.test_labels)
    ]:
        if not os.path.exists(op): continue
        print(f"\n[{name}] Building Sequences...")

        df_op, df_sp, df_lb = pd.read_csv(op), pd.read_csv(sp), pd.read_csv(lb)
        vecs = preprocessor.build_vehicle_sequences(df_op, df_sp, df_lb, mode="val")

        ldr = DataLoader(ScaniaEvalDataset(vecs, preprocessor, t_origin),
                         batch_size=args.batch_size, collate_fn=collate_eval, shuffle=False)

        out = predict_and_eval(model, ldr, device, bin_edges, is_internal=False)

        y_pred = map_RUL_to_classes(out["rul"])
        y_true = out["true"]

        m = compute_scania_metrics(y_true, y_pred, cost_matrix=COST_MATRIX)

        counts = np.bincount(out["router"], minlength=3)
        print(f"[{name}] Report:")
        print(f"  > Avg Cost: {m['avg_cost']:.2f}")
        print(f"  > F1 Macro: {m['f1_macro']:.4f}")
        print(f"  > Router:   N={counts[0]}, W={counts[1]}, I={counts[2]}")
        print(f"  > Alpha:    μ={np.mean(out['alpha']):.3f}")

    # -----------------------------------------------------
    # Held-out survival test
    # -----------------------------------------------------
    if args.train_oper and os.path.exists(args.train_oper):
        print("\n[Survival-Test] Building Held-out Survival Test Set...")
        df_tr_oper = pd.read_csv(args.train_oper)
        df_tr_spec = pd.read_csv(args.train_spec)
        df_tr_tte = pd.read_csv(args.train_tte)

        v_tr = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")

        vid_split = split_scania_vids(
            df_tr_tte,
            seed=args.split_seed,
            selection_val_ratio=args.selection_val_ratio,
            survival_test_ratio=args.survival_test_ratio,
        )
        v_int = [v for v in v_tr if int(v.get("vid", 0)) in vid_split.survival_test]

        ldr_int = DataLoader(
            ScaniaInternalSurvDataset(
                v_int,
                bin_edges[-1],
                preprocessor,
                t_origin,
                bin_edges,
                landmark_mode=args.surv_landmark_mode,
                landmark_seed=args.surv_landmark_seed,
                split_name="survival_test",
                label_time=args.surv_label_time,
            ),
            batch_size=args.batch_size, collate_fn=collate_internal_surv, shuffle=False
        )

        print(f"[Survival-Test] Running Metrics on {len(ldr_int.dataset)} samples...")
        print(
            f"[Survival-Test] Landmark mode={args.surv_landmark_mode}, "
            f"landmark_seed={args.surv_landmark_seed}, label_time={args.surv_label_time}"
        )
        m = predict_and_eval(model, ldr_int, device, bin_edges, is_internal=True)

        print(f"[Survival-Test] Results:")
        print(f"  > C-index:  {m['c_index']:.4f}")
        print(f"  > IBS:      {m['ibs']:.4f}")
        print(f"  > TD-AUC:   {m['td_auc']:.4f}")
        print(f"  > RUL RMSE: {m['rul_rmse_A']:.2f}   RUL MAE: {m['rul_mae_A']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # 路径参数
    p.add_argument("--val_oper", required=True)
    p.add_argument("--val_spec", required=True)
    p.add_argument("--val_labels", required=True)
    p.add_argument("--test_oper", required=True)
    p.add_argument("--test_spec", required=True)
    p.add_argument("--test_labels", required=True)
    p.add_argument("--preproc_state", required=True)
    p.add_argument("--ckpt", required=True)

    # 内部验证参数
    p.add_argument("--train_oper", default=None)
    p.add_argument("--train_spec", default=None)
    p.add_argument("--train_tte", default=None)
    p.add_argument("--selection_val_ratio", type=float, default=0.15)
    p.add_argument("--survival_test_ratio", type=float, default=0.15)
    p.add_argument("--split_seed", type=int, default=42,
                   help="vid 划分种子, 与 args.seed 解耦, 多 seed 评估时保持一致")
    p.add_argument("--surv_landmark_mode", choices=["last", "random_fixed"], default="last",
                   help="Survival-Test 输入窗口口径：last=原末端窗口；random_fixed=每车固定随机截到一个时刻")
    p.add_argument("--surv_landmark_seed", type=int, default=42)
    p.add_argument("--surv_label_time", choices=["absolute", "residual"], default="absolute",
                   help="Survival-Test 标签时间轴：absolute=绝对TTE；residual=从随机时刻t0起算并使用条件生存曲线")

    # 默认/兼容参数
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--T_max", type=float, default=1000.0)
    p.add_argument("--num_surv_bins", type=int, default=50)
    p.add_argument("--train_max_windows", type=int, default=32)

    # 模型参数 (需与训练时一致)
    p.add_argument("--rformer_dim", type=int, default=128)
    p.add_argument("--rformer_head", type=int, default=4)
    p.add_argument("--rformer_layer", type=int, default=2)
    p.add_argument("--rformer_win_len", type=int, default=8)
    p.add_argument("--num_experts", type=int, default=3)
    p.add_argument("--router_scale", type=float, default=20.0)
    p.add_argument("--bge_model", default="BAAI/bge-m3")
    p.add_argument("--bge_pooling", default="cls")
    p.add_argument("--bge_max_len", type=int, default=256)
    p.add_argument("--reprog_heads", type=int, default=4)
    p.add_argument("--reprog_dropout", type=float, default=0.1)
    p.add_argument("--moe_hidden", type=int, default=512)
    p.add_argument("--moe_out", type=int, default=128)
    p.add_argument("--moe_layers", type=int, default=2)
    p.add_argument("--moe_dropout", type=float, default=0.1)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--loss_consistency_weight", type=float, default=1.0)
    p.add_argument("--loss_feat_align_weight", type=float, default=1.0)
    p.add_argument("--loss_prob_align_weight", type=float, default=0.5)
    p.add_argument("--teacher_label_smooth", type=float, default=0.1)
    p.add_argument("--bge_hidden", type=int, default=1024)

    main(p.parse_args())
