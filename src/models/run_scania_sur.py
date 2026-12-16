import argparse
import random
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn as nn

from torch import optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from types import SimpleNamespace as _SNS
from sklearn.model_selection import train_test_split

# 本地模块导入
from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor, HIST_COLS
from src.scania_split import filter_vids, split_scania_vids
#from src.model import ScaniaFaultModel
from src.model_pooling import ScaniaFaultModel
#from src.model_normal_expert import ScaniaFaultModel
from src.utils.lossfunction import discrete_survival_nll_pure as discrete_survival_nll
from src.utils.lossfunction import calculate_expected_time
# 禁用 Tokenizer 并行以防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ==========================================================
# 1. Utilities
# ==========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def group_split_by_vid(vehicles, test_size: float, seed: int):
    # 简单的按 VID 划分，也可以改为分层抽样
    vids = sorted({int(v.get("vid", 0)) for v in vehicles})
    tr_vids, va_vids = train_test_split(vids, test_size=test_size, random_state=seed)
    tr_vids = set(tr_vids)
    va_vids = set(va_vids)
    v_train = [v for v in vehicles if int(v.get("vid", 0)) in tr_vids]
    v_val = [v for v in vehicles if int(v.get("vid", 0)) in va_vids]
    return v_train, v_val, len(vids), len(tr_vids), len(va_vids)


def _stable_vehicle_seed(base_seed: int, vid: int, split_name: str) -> int:
    split_code = sum((i + 1) * ord(ch) for i, ch in enumerate(str(split_name)))
    return (int(base_seed) * 1000003 + int(vid) * 9176 + split_code) % (2 ** 32)


def _landmark_indices_for_vehicle(
    v,
    preprocessor,
    landmark_mode: str,
    landmark_seed: int,
    num_landmarks: int,
    split_name: str,
):
    seq = v["seq"]
    T = int(seq.shape[0])
    if T <= 0:
        return []

    if landmark_mode == "last":
        return [T - 1]

    min_idx = min(max(int(preprocessor.patch_len) - 1, 0), T - 1)
    # Keep at least one future observation for censored residual time when possible.
    max_idx = T - 2 if T >= 2 else T - 1
    if max_idx < min_idx:
        max_idx = T - 1

    rng = np.random.default_rng(
        _stable_vehicle_seed(landmark_seed, int(v.get("vid", 0)), split_name)
    )
    if landmark_mode == "random_fixed":
        return [int(rng.integers(min_idx, max_idx + 1))]
    if landmark_mode == "multi_fixed":
        k = max(1, int(num_landmarks))
        if max_idx >= min_idx:
            return [int(x) for x in rng.integers(min_idx, max_idx + 1, size=k)]
        return [T - 1]
    raise ValueError(f"Unknown landmark_mode: {landmark_mode}")


def _label_at_landmark(v, landmark_idx: int, landmark_mode: str):
    time_raw = np.asarray(v.get("time_raw", []), dtype=np.float32).reshape(-1)
    seq_len = int(v["seq"].shape[0])
    idx = int(np.clip(landmark_idx, 0, max(seq_len - 1, 0)))
    repair_flag = int(v.get("repair_flag", 0))

    if landmark_mode == "last":
        T_obs = int(v.get("T_observed", seq_len))
        Y = float(v.get("tte", T_obs)) if repair_flag == 1 else float(T_obs)
        return max(1e-5, Y), float(repair_flag)

    if len(time_raw) == 0:
        # Fallback for malformed rows; this preserves a valid survival label.
        if repair_flag == 1:
            Y = float(v.get("tte", seq_len)) - float(idx)
        else:
            Y = float(seq_len - 1 - idx)
        return max(1e-5, Y), float(repair_flag)

    t0 = float(time_raw[idx])
    if repair_flag == 1:
        Y = float(v.get("tte", time_raw[-1])) - t0
        delta = 1.0
    else:
        # Right-censored at the last observed timestamp after the selected landmark.
        Y = float(time_raw[-1]) - t0
        delta = 0.0
    return max(1e-5, Y), delta


def collect_landmark_label_times(
    vehicles,
    preprocessor,
    landmark_mode: str,
    landmark_seed: int,
    num_landmarks: int,
    split_name: str,
):
    times, events = [], []
    for v in vehicles:
        for idx in _landmark_indices_for_vehicle(
            v, preprocessor, landmark_mode, landmark_seed, num_landmarks, split_name
        ):
            Y, delta = _label_at_landmark(v, idx, landmark_mode)
            times.append(float(Y))
            events.append(int(delta))
    return times, events


# ==========================================================
# 2. Dataset Class (集成非线性分箱)
# ==========================================================
class ScaniaSurvivalDataset(Dataset):
    def __init__(
        self,
        vehicles_list,
        preprocessor,
        bin_edges,
        mode: str = "train",
        T_max=None,
        landmark_mode: str = "last",
        landmark_seed: int = 42,
        num_landmarks: int = 1,
        split_name: str | None = None,
    ):
        self.items = []
        self.event_flags = []
        # 【核心】接收外部计算好的分位数边界
        self.bin_edges = bin_edges
        self.num_bins = len(bin_edges) - 1
        self.mode = mode
        self.T_max = float(T_max)
        self.landmark_mode = landmark_mode
        self.label_time = "absolute_tte" if landmark_mode == "last" else "residual_time_from_landmark"
        split_name = split_name or mode

        for v in vehicles_list:
            seq = v["seq"]
            for landmark_idx in _landmark_indices_for_vehicle(
                v, preprocessor, landmark_mode, landmark_seed, num_landmarks, split_name
            ):
                Y, delta = _label_at_landmark(v, landmark_idx, landmark_mode)

                # 数值稳定截断
                Y_clamped = max(1e-5, min(Y, self.T_max))

                # 【核心】使用 searchsorted 进行非线性分箱查找
                # bin_edges 可能是 [0, 500, 800, 900, 1000] 这种非线性的
                time_idx = np.searchsorted(self.bin_edges, Y_clamped, side='right') - 1
                time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

                seq_use = seq if landmark_mode == "last" else seq[: int(landmark_idx) + 1]
                X_np, M_v = preprocessor.build_patches(seq_use)

                self.items.append((
                    torch.from_numpy(X_np.astype(np.float32)),  # xb
                    torch.from_numpy(M_v.astype(np.int64)),  # maskb (1=Valid)
                    torch.tensor(time_idx, dtype=torch.long),
                    torch.tensor(delta, dtype=torch.float32),
                    torch.tensor(int(v.get("vid", 0)), dtype=torch.long),
                    torch.tensor(Y, dtype=torch.float32),
                ))
                self.event_flags.append(int(delta))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def transformer_collate_fn_surv(batch):
    X, M, T, D, V, Y = zip(*batch)
    return (
        torch.stack(X).float(),
        torch.stack(M).long(),
        torch.stack(T).long(),
        torch.stack(D).float(),
        torch.stack(V).long(),
        torch.stack(Y).float()
    )


# ==========================================================
# 3. Training Function
# ==========================================================
def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    # 增加 reg_loss 的记录
    meters = {'loss': [], 'nll': [], 'route_sup': [], 'alpha_loss': [], 'reg_rmse': []}

    all_teacher_ids = []

    # ================= [新增] 准备分箱中心点 =================
    # 我们需要用它来把概率分布变成具体的数值
    bin_edges = loader.dataset.bin_edges
    # 计算中心点: (Edge[i] + Edge[i+1]) / 2
    bin_centers_np = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_centers = torch.tensor(bin_centers_np, device=device).float()
    T_max_train = float(bin_edges[-1])  # 与 eval 端 T_max = bin_edges[-1] 对齐
    # =======================================================

    try:
        current_bias = model.rformer.fusion_layer.gate_net[2].bias.mean().item()
    except:
        current_bias = 0.0

    pbar = tqdm(loader, desc=f"Ep {epoch} (Bias={current_bias:.2f})")

    # 注意：这里解包出了 Y (真实时间)
    for step, (xb, maskb, time_idx, delta, _, Y) in enumerate(pbar, start=1):
        xb, maskb = xb.to(device), maskb.to(device)
        time_idx, delta = time_idx.to(device), delta.to(device)
        Y = Y.to(device)  # 真实寿命

        optimizer.zero_grad()

        out = model(xb, padding_mask=maskb, raw_x=xb)

        if "teacher_target" in out and out["teacher_target"] is not None:
            ids = out["teacher_target"].detach().cpu().numpy()
            all_teacher_ids.extend(ids)

        # 1. 主任务 NLL Loss (优化分布形状/排序)
        loss_nll = criterion(out["hazard_logits"], time_idx, delta, eps=1e-7)

        # ================= 校准回归 Loss (优化绝对数值, 与 eval 口径一致) =================
        # A. E[T] 使用尾部修正口径: Σ P(T=t)*t + P(T>T_max)*T_max
        pred_expected_time = calculate_expected_time(
            out["hazard_logits"], bin_centers, T_max=T_max_train
        )

        # B. 已发生故障样本 (delta=1) 的 RMSE
        mask_uncensored = (delta == 1).float()
        num_uncensored = mask_uncensored.sum()
        if num_uncensored > 0:
            mse = (mask_uncensored * (pred_expected_time - Y) ** 2).sum() / num_uncensored
            loss_reg = torch.sqrt(mse + 1e-6)
        else:
            loss_reg = torch.tensor(0.0, device=device)

        # C. Censored 样本的单边惩罚: 若预测寿命 < 已观察到的 Y, 才惩罚
        mask_censored = (delta == 0).float()
        num_censored = mask_censored.sum()
        if num_censored > 0:
            cens_excess = F.relu(Y - pred_expected_time)  # 只惩罚低估
            mse_cens = (mask_censored * cens_excess ** 2).sum() / num_censored
            loss_cens = torch.sqrt(mse_cens + 1e-6)
        else:
            loss_cens = torch.tensor(0.0, device=device)

        # D. 权重 (组 2: 双权重减半, 换 IBS 校准回升)
        reg_weight = 0.8
        cens_weight = 0.15
        # =================================================================

        # 2. 辅助 Loss
        loss_route_sup = out.get("loss_route", torch.tensor(10.0, device=device))
        loss_alpha = out.get("loss_alpha", torch.tensor(20.0, device=device))

        # 3. 总 Loss
        final_loss = loss_nll + loss_route_sup + (reg_weight * loss_reg) + (cens_weight * loss_cens)

        final_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        meters['loss'].append(final_loss.item())
        meters['nll'].append(loss_nll.item())
        meters['route_sup'].append(loss_route_sup.item())
        meters['alpha_loss'].append(loss_alpha.item())
        meters['reg_rmse'].append(loss_reg.item())  # 记录 RMSE

        if step % 20 == 0:
            curr_alpha = out.get("alpha", torch.tensor([0.5])).mean().item()
            if step % 100 == 0:
                # 打印当前的 RMSE，让你实时看到是否在下降
                pbar.write(
                    f"[Step {step}] Alpha: {curr_alpha:.3f} | Loss: {final_loss.item():.2f} | RMSE: {loss_reg.item():.1f}")

            ti_count = np.sum(np.array(all_teacher_ids) == 2) if len(all_teacher_ids) > 0 else 0

            pbar.set_postfix({
                'L': f"{final_loss.item():.2f}",
                'NLL': f"{loss_nll.item():.2f}",
                'RMSE': f"{loss_reg.item():.1f}",  # 把这个加到进度条里
                'AlphaV': f"{curr_alpha:.2f}",
                'T_I': f"{ti_count}"
            })

    return {k: np.mean(v) for k, v in meters.items()}

# ==========================================================
# 4. Evaluation Function
# ==========================================================
def concordance_index(risk, time, event, max_samples=3000):
    n = len(risk)
    idx = np.arange(n)
    if n > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(idx, size=max_samples, replace=False)
        risk, time, event = risk[idx], time[idx], event[idx]
        n = len(risk)
    num, den = 0.0, 0.0
    for i in range(n):
        if event[i] != 1: continue
        for j in range(n):
            if time[j] <= time[i]: continue
            den += 1.0
            if risk[i] > risk[j]:
                num += 1.0
            elif risk[i] == risk[j]:
                num += 0.5
    return num / den if den > 0 else float("nan")


@torch.no_grad()
def evaluate_survival_metrics(model, loader, device, mode="val"):
    model.eval()
    all_time, all_event, all_risk, nlls = [], [], [], []
    router_choices, alpha_vals = [], []
    teacher_choices = []

    # 非线性分箱中心点
    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()
    T_max_eval = float(bin_edges[-1])

    for xb, maskb, time_idx, delta, _, Y in tqdm(loader, desc=f"Eval {mode}"):
        xb, maskb = xb.to(device), maskb.to(device)
        time_idx, delta = time_idx.to(device), delta.to(device)

        out = model(xb, padding_mask=maskb, raw_x=xb)

        if "top1" in out and out["top1"] is not None:
            router_choices.extend(out["top1"].detach().cpu().numpy())
        if "teacher_target" in out and out["teacher_target"] is not None:
            teacher_choices.extend(out["teacher_target"].detach().cpu().numpy())
        if "alpha" in out and out["alpha"] is not None:
            alpha_vals.extend(out["alpha"].view(-1).detach().cpu().numpy())

        # Risk 计算 (尾部修正口径, 与 eval4downstream.py 一致)
        h = torch.sigmoid(out["hazard_logits"])
        h = torch.clamp(h, min=1e-7, max=1.0 - 1e-7)
        log_S = torch.cumsum(torch.log(1 - h), dim=1)
        pad = torch.zeros(h.size(0), 1, device=device)
        log_f = torch.log(h) + torch.cat([pad, log_S[:, :-1]], dim=1)
        f_prob = torch.exp(log_f)

        S_last = torch.exp(log_S[:, -1])
        E_T = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1) + S_last * T_max_eval
        risk = -E_T

        all_time.append(Y.detach().cpu())
        all_event.append(delta.detach().cpu())
        all_risk.append(risk.detach().cpu())

        loss = discrete_survival_nll(out["hazard_logits"], time_idx, delta, eps=1e-7)
        nlls.append(loss.item())

    times = torch.cat(all_time).cpu().numpy()
    events = torch.cat(all_event).cpu().numpy().astype(int)
    risks = torch.cat(all_risk).cpu().numpy()

    # ---- 分布统计 ----
    student_str = "N/A"
    if len(router_choices) > 0:
        counts = np.bincount(np.asarray(router_choices, dtype=np.int64), minlength=3)
        student_str = f"N={counts[0]}, W={counts[1]}, I={counts[2]}"

    teacher_str = "N/A"
    if len(teacher_choices) > 0:
        tcounts = np.bincount(np.asarray(teacher_choices, dtype=np.int64), minlength=3)
        teacher_str = f"N={tcounts[0]}, W={tcounts[1]}, I={tcounts[2]}"

    alpha_str = "N/A"
    if len(alpha_vals) > 0:
        alpha_str = f"μ={np.mean(alpha_vals):.2f}, σ={np.std(alpha_vals):.2f}"

    cidx = concordance_index(risks, times, events)
    mean_nll = float(np.mean(nlls))

    print(f"\n[{mode}] Metrics:")
    print(f"  > NLL: {mean_nll:.4f}, C-index: {cidx:.4f}")
    print(f"  > Student Router: {student_str}")
    print(f"  > Teacher Router: {teacher_str}")
    print(f"  > Alpha:  {alpha_str}")
    print("=" * 40 + "\n")

    return mean_nll, cidx


# ==========================================================
# 5. Main
# ==========================================================
def main(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    print("[Data] Loading CSVs...")
    df_tr_oper = pd.read_csv(args.train_oper)
    df_tr_tte = pd.read_csv(args.train_tte)
    df_tr_spec = pd.read_csv(args.train_spec)

    split_seed = int(getattr(args, "split_seed", 42))
    selection_val_ratio = float(getattr(args, "selection_val_ratio", 0.15))
    survival_test_ratio = float(getattr(args, "survival_test_ratio", 0.15))
    vid_split = split_scania_vids(
        df_tr_tte,
        seed=split_seed,
        selection_val_ratio=selection_val_ratio,
        survival_test_ratio=survival_test_ratio,
    )
    print(
        "[Split] Vehicle-level stratified split: "
        f"train={len(vid_split.train)}, selection-val={len(vid_split.selection_val)}, "
        f"survival-test={len(vid_split.survival_test)}"
    )

    df_fit_oper = filter_vids(df_tr_oper, vid_split.train)
    df_fit_spec = filter_vids(df_tr_spec, vid_split.train)

    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len, stride=args.rformer_win_len,
        max_patches=getattr(args, 'train_max_windows', 32),
    )
    preprocessor.fit(df_fit_oper, df_fit_spec)
    vehicles_full = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")
    v_train = [v for v in vehicles_full if int(v.get("vid", 0)) in vid_split.train]
    v_val_internal = [v for v in vehicles_full if int(v.get("vid", 0)) in vid_split.selection_val]

    landmark_mode = str(getattr(args, "landmark_mode", "last"))
    landmark_seed = int(getattr(args, "landmark_seed", args.seed))
    num_landmarks = int(getattr(args, "num_landmarks", 1))

    T_list_train, event_list_train = collect_landmark_label_times(
        v_train,
        preprocessor,
        landmark_mode=landmark_mode,
        landmark_seed=landmark_seed,
        num_landmarks=num_landmarks,
        split_name="train",
    )
    global_T_max = max(T_list_train) if T_list_train else 100.0

    # ======================================================
    # 【核心修正】计算全局分位数边界 (Quantile Binning)
    # ======================================================
    print("[Preproc] Calculating Quantile Bin Edges...")
    failure_times = [
        float(t) for t, e in zip(T_list_train, event_list_train) if int(e) == 1
    ]

    if len(failure_times) < 10:
        print("Warning: Not enough failure samples, using linspace.")
        global_bin_edges = np.linspace(0, global_T_max, args.num_surv_bins + 1)
    else:
        q_steps = np.linspace(0, 100, args.num_surv_bins + 1)
        global_bin_edges = np.percentile(failure_times, q_steps)

    global_bin_edges[0] = 0.0
    global_bin_edges[-1] = max(global_bin_edges[-1], global_T_max) + 1e-3
    global_bin_edges = np.unique(global_bin_edges)
    global_bin_edges.sort()

    print(
        f"  > Landmark mode: {landmark_mode} "
        f"(seed={landmark_seed}, num_landmarks={num_landmarks})"
    )
    print(f"  > Label time: {'absolute TTE' if landmark_mode == 'last' else 'residual time from sampled landmark'}")
    print(f"  > Global T_max: {global_T_max:.1f}")

    # ======================================================
    # 【核心修正】立即保存预处理状态 (确保评估脚本可用)
    # ======================================================
    input_dim = v_train[0]["seq"].shape[-1]

    print(f"[Save] Saving preprocessor state to {args.preproc_state_path}...")
    preproc_state = {
        # ========= survival 分箱（评估脚本积分必用）=========
        "bin_edges": global_bin_edges,  # 你评估脚本优先读取这个
        "global_bin_edges": global_bin_edges,  # 兼容旧脚本/其他分支
        "num_surv_bins": int(len(global_bin_edges) - 1),
        "global_T_max": float(global_T_max),  # 评估时防止 T_max 不一致
        "T_max": float(global_T_max),  # 再加一个同义 key，兼容一些旧写法

        # ========= scaler（你评估脚本会多路兼容读取）=========
        "diff_scaler": preprocessor.diff_scaler,  # 你评估脚本首选 diff_scaler
        "scaler": preprocessor.diff_scaler,  # 兼容旧键名 scaler

        # ========= 输入维度 / 特征相关 =========
        "input_dim": int(input_dim),
        "real_input_dim": int(input_dim),  # 你 eval 里会 state.get("real_input_dim", 14)

        # ========= spec 相关（避免 Spec_0 / vocab 缺失）=========
        "spec_vocab": getattr(preprocessor, "spec_vocab", None),
        "spec_num_classes": getattr(preprocessor, "spec_num_classes", None),

        # ========= patch / window 超参（避免 train-eval 不一致）=========
        "patch_len": int(args.rformer_win_len),
        "stride": int(args.rformer_win_len),
        "train_max_windows": int(getattr(args, "train_max_windows", 32)),
        "landmark_mode": landmark_mode,
        "landmark_seed": landmark_seed,
        "num_landmarks": num_landmarks,
        "label_time": "absolute_tte" if landmark_mode == "last" else "residual_time_from_landmark",
        "split_seed": split_seed,
        "selection_val_ratio": selection_val_ratio,
        "survival_test_ratio": survival_test_ratio,
        "train_vids": sorted(vid_split.train),
        "selection_val_vids": sorted(vid_split.selection_val),
        "survival_test_vids": sorted(vid_split.survival_test),

        # ========= 其它可选：记录数据列名方便 debug =========
        "hist_cols": HIST_COLS,  # 可选：如果 HIST_COLS 很大不想存可删
    }

    # 额外：有些 scaler 是 sklearn 的 StandardScaler，单独存 mean/scale 以防 pickle 版本坑
    try:
        if hasattr(preprocessor.diff_scaler, "mean_") and hasattr(preprocessor.diff_scaler, "scale_"):
            preproc_state["diff_scaler_mean"] = np.asarray(preprocessor.diff_scaler.mean_)
            preproc_state["diff_scaler_scale"] = np.asarray(preprocessor.diff_scaler.scale_)
    except Exception as e:
        print(f"[Save] Warning: scaler mean/scale not saved: {e}")

    os.makedirs(os.path.dirname(args.preproc_state_path), exist_ok=True)
    torch.save(preproc_state, args.preproc_state_path)
    print("  > Preprocessor state saved successfully.")

    # Experiment orchestrators use nested per-variant checkpoint paths.
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)


    # ======================================================
    # 数据集分割与加载
    # 固定 vid 划分与训练 seed 解耦，保证所有变体使用同一数据划分。
    # ======================================================
    train_dataset = ScaniaSurvivalDataset(
        v_train,
        preprocessor,
        global_bin_edges,
        "train",
        T_max=global_T_max,
        landmark_mode=landmark_mode,
        landmark_seed=landmark_seed,
        num_landmarks=num_landmarks,
        split_name="train",
    )
    val_dataset = ScaniaSurvivalDataset(
        v_val_internal,
        preprocessor,
        global_bin_edges,
        "val",
        T_max=global_T_max,
        landmark_mode=landmark_mode,
        landmark_seed=landmark_seed,
        num_landmarks=1 if landmark_mode == "multi_fixed" else num_landmarks,
        split_name="selection",
    )

    train_flags = np.array(train_dataset.event_flags, dtype=np.int64)
    n0, n1 = (train_flags == 0).sum(), (train_flags == 1).sum()
    weights = np.zeros_like(train_flags, dtype=np.float64)
    if n0 > 0: weights[train_flags == 0] = 1.0 / np.sqrt(n0)
    if n1 > 0: weights[train_flags == 1] = (1.0 / np.sqrt(n1)) * 3.0
    sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), len(weights))

    loader_tr = DataLoader(
        train_dataset,
        batch_size=args.batch_size, collate_fn=transformer_collate_fn_surv,
        num_workers=args.num_workers, sampler=sampler
    )
    loader_val_int = DataLoader(
        val_dataset,
        batch_size=args.batch_size, collate_fn=transformer_collate_fn_surv, num_workers=args.num_workers
    )

    # Config & Model Initialization
    try:
        idx_459 = [HIST_COLS.index(f"459_{i}") for i in range(20)]
    except:
        idx_459 = []

    bge_cfg = _SNS(
        model=args.bge_model, pooling=args.bge_pooling, max_len=args.bge_max_len,
        reprog_heads=args.reprog_heads, reprog_dropout=args.reprog_dropout,
        idx_459_in_hist=idx_459, router_scale=args.router_scale, num_experts=args.num_experts
    )
    cfg = _SNS(
        task="survival", num_surv_bins=len(global_bin_edges) - 1,
        patch_len=args.rformer_win_len, input_channels=input_dim,
        d_model=args.rformer_dim, nhead=args.rformer_head, num_layers=args.rformer_layer,
        bge_cfg=bge_cfg, moe_hidden=args.moe_hidden, moe_out=args.moe_out,
        moe_layers=args.moe_layers, moe_dropout=args.moe_dropout,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, num_experts=args.num_experts,
        loss_consistency_weight=args.loss_consistency_weight,
        loss_prob_align_weight=args.loss_prob_align_weight,
        loss_feat_align_weight=args.loss_feat_align_weight,
        teacher_label_smooth=args.teacher_label_smooth
    )

    model = ScaniaFaultModel(cfg).to(device)

    print("\n[Init] Force initializing GateNet Bias to -2.0...")
    try:
        model._ensure_rformer(input_dim, device)
        nn.init.constant_(model.rformer.fusion_layer.gate_net[2].bias, -2.0)
        print(f"  > Verified Bias: {model.rformer.fusion_layer.gate_net[2].bias.mean().item():.4f}")
    except Exception as e:
        print(f"  > Init Warning: {e}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training Loop
    print("\n[Train] Start Training...")
    best_cindex = -1.0
    patience = 5
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        logs = train_one_epoch(model, loader_tr, optimizer, discrete_survival_nll, device, epoch)
        scheduler.step()

        print(f"[Ep {epoch}] L: {logs['loss']:.3f} | NLL: {logs['nll']:.3f} | Sup: {logs['route_sup']:.3f}")

        _, c_index_val = evaluate_survival_metrics(model, loader_val_int, device, mode="Val")

        if c_index_val > best_cindex + 1e-4:
            best_cindex = c_index_val
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"--> New Best! ({best_cindex:.4f})")
        else:
            no_improve += 1
            print(f"--> Patience {no_improve}/{patience} (Best: {best_cindex:.4f})")
            if no_improve >= patience:
                print("Early Stopping.")
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Data Paths
    p.add_argument("--train_oper", required=True)
    p.add_argument("--train_tte", required=True)
    p.add_argument("--train_spec", required=True)
    # Training Params
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", default="checkpoints/scania_best.pt")
    p.add_argument("--preproc_state_path", default="checkpoints/preproc.pt")
    p.add_argument("--split_seed", type=int, default=42,
                   help="固定 vid 划分种子, 与训练 seed 解耦, 保证多 seed 评估对象一致")
    p.add_argument("--selection_val_ratio", type=float, default=0.15)
    p.add_argument("--survival_test_ratio", type=float, default=0.15)
    p.add_argument(
        "--landmark_mode",
        choices=["last", "random_fixed", "multi_fixed"],
        default="last",
        help="last=原始整车末端窗口+绝对TTE; random_fixed=每车固定随机时刻+residual survival time",
    )
    p.add_argument("--landmark_seed", type=int, default=42)
    p.add_argument("--num_landmarks", type=int, default=1,
                   help="multi_fixed 时每车展开的固定随机 landmark 数")

    # Model Params
    p.add_argument("--num_surv_bins", type=int, default=50)
    p.add_argument("--rformer_win_len", type=int, default=8)
    p.add_argument("--rformer_dim", type=int, default=128)
    p.add_argument("--rformer_head", type=int, default=4)
    p.add_argument("--rformer_layer", type=int, default=2)
    p.add_argument("--num_experts", type=int, default=3)
    p.add_argument("--bge_model", default="BAAI/bge-m3")
    p.add_argument("--bge_hidden", type=int, default=1024)
    p.add_argument("--bge_pooling", default="cls")
    p.add_argument("--bge_max_len", type=int, default=256)
    p.add_argument("--reprog_heads", type=int, default=4)
    p.add_argument("--reprog_dropout", type=float, default=0.1)
    p.add_argument("--router_scale", type=float, default=20.0)
    p.add_argument("--router_tau", type=float, default=1.0)
    p.add_argument("--moe_hidden", type=int, default=512)
    p.add_argument("--moe_out", type=int, default=128)
    p.add_argument("--moe_layers", type=int, default=2)
    p.add_argument("--moe_dropout", type=float, default=0.1)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)

    # Loss Weights
    p.add_argument("--loss_consistency_weight", type=float, default=1.0)
    p.add_argument("--loss_feat_align_weight", type=float, default=1.0)
    p.add_argument("--loss_prob_align_weight", type=float, default=0.5)
    p.add_argument("--teacher_label_smooth", type=float, default=0.1)
    p.add_argument("--train_max_windows", type=int, default=32)
    args = p.parse_args()
    main(args)
