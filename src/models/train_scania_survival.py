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
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor, HIST_COLS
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


# ==========================================================
# 2. Dataset Class (集成非线性分箱)
# ==========================================================
class ScaniaSurvivalDataset(Dataset):
    def __init__(self, vehicles_list, preprocessor, bin_edges, mode: str = "train", T_max=None):
        self.items = []
        # 【核心】接收外部计算好的分位数边界
        self.bin_edges = bin_edges
        self.num_bins = len(bin_edges) - 1
        self.mode = mode
        self.T_max = float(T_max)

        for v in vehicles_list:
            seq = v["seq"]
            T_obs = int(v.get("T_observed", len(seq)))
            repair_flag = int(v.get("repair_flag", 0))

            tte = v.get("tte", None)
            Y = float(tte) if tte is not None else float(T_obs)
            delta = 1.0 if repair_flag == 1 else 0.0

            # 数值稳定截断
            Y_clamped = max(1e-5, min(Y, self.T_max))

            # 【核心】使用 searchsorted 进行非线性分箱查找
            # bin_edges 可能是 [0, 500, 800, 900, 1000] 这种非线性的
            time_idx = np.searchsorted(self.bin_edges, Y_clamped, side='right') - 1
            time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

            # 构建 Patch
            X_np, M_v = preprocessor.build_patches(seq)

            self.items.append((
                torch.from_numpy(X_np.astype(np.float32)),  # xb
                torch.from_numpy(M_v.astype(np.int64)),  # maskb (1=Valid)
                torch.tensor(time_idx, dtype=torch.long),
                torch.tensor(delta, dtype=torch.float32),
                torch.tensor(int(v.get("vid", 0)), dtype=torch.long),
                torch.tensor(Y, dtype=torch.float32),
            ))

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
    bin_edges = loader.dataset.bin_edges
    # 计算中心点: (Edge[i] + Edge[i+1]) / 2
    bin_centers_np = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_centers = torch.tensor(bin_centers_np, device=device).float()
    # =======================================================

    for xb, maskb, time_idx, delta, _, Y in tqdm(loader, desc=f"Ep {epoch}"):
        xb, maskb = xb.to(device), maskb.to(device)
        time_idx, delta = time_idx.to(device), delta.to(device)
        Y = Y.to(device)  # 真实寿命

        optimizer.zero_grad()

        out = model(xb, padding_mask=maskb, raw_x=xb)

        # 1. 主任务 NLL Loss (优化分布形状/排序)
        loss_nll = criterion(out["hazard_logits"], time_idx, delta, eps=1e-7)

        # ================= [新增] 校准回归 Loss (优化绝对数值) =================
        # A. 计算模型预测的期望时间
        pred_expected_time = calculate_expected_time(out["hazard_logits"], bin_centers)

        # B. 只对已发生故障的样本 (delta=1) 计算回归误差
        # 因为 censored 样本的真实 Y 未知 (只知道 > Y)，不能做 MSE
        mask_uncensored = (delta == 1).float()
        num_uncensored = mask_uncensored.sum()

        if num_uncensored > 0:
            # MSE Loss
            mse = (mask_uncensored * (pred_expected_time - Y) ** 2).sum() / num_uncensored
            # 使用 RMSE 形式，梯度更稳定，量级也更容易控制
            loss_reg = torch.sqrt(mse + 1e-6)
        else:
            loss_reg = torch.tensor(0.0, device=device)

        # C. 设置回归权重 (Alpha)
        reg_weight = 0.5
        # =================================================================

        # 2. 辅助 Loss
        loss_route_sup = out.get("loss_route", torch.tensor(10.0, device=device))

        # 3. 总 Loss
        final_loss = loss_nll + loss_route_sup + (reg_weight * loss_reg)
        #final_loss = loss_nll +  (reg_weight * loss_reg)

        final_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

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
    all_time, all_event, all_risk = [], [], []

    # 非线性分箱中心点
    bin_edges = loader.dataset.bin_edges
    bin_centers = torch.tensor((bin_edges[:-1] + bin_edges[1:]) / 2.0, device=device).float()

    for xb, maskb, time_idx, delta, _, Y in tqdm(loader, desc=f"Eval {mode}"):
        xb, maskb = xb.to(device), maskb.to(device)
        time_idx, delta = time_idx.to(device), delta.to(device)

        out = model(xb, padding_mask=maskb, raw_x=xb)

        # Risk 计算
        h = torch.sigmoid(out["hazard_logits"])
        h = torch.clamp(h, min=1e-7, max=1.0 - 1e-7)
        log_S = torch.cumsum(torch.log(1 - h), dim=1)
        pad = torch.zeros(h.size(0), 1, device=device)
        log_f = torch.log(h) + torch.cat([pad, log_S[:, :-1]], dim=1)
        f_prob = torch.exp(log_f)
        f_prob = f_prob / (f_prob.sum(dim=1, keepdim=True) + 1e-8)

        E_T = (f_prob * bin_centers.unsqueeze(0)).sum(dim=1)
        risk = -E_T

        all_time.append(Y.detach().cpu())
        all_event.append(delta.detach().cpu())
        all_risk.append(risk.detach().cpu())

    times = torch.cat(all_time).cpu().numpy()
    events = torch.cat(all_event).cpu().numpy().astype(int)
    risks = torch.cat(all_risk).cpu().numpy()

    return concordance_index(risks, times, events)


def report_best_checkpoint(model, path, vehicles, preprocessor, edges, device):
    import eval4downstream as evaluation

    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    dataset = evaluation.ScaniaInternalSurvDataset(vehicles, edges[-1], preprocessor, 0.0, edges)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=evaluation.collate_internal_surv)
    scores = evaluation.predict_and_eval(model, loader, device, edges, is_internal=True)
    print(
        f"[Val-Int] C-index: {scores['c_index']:.4f} | IBS: {scores['ibs']:.4f} | "
        f"TD-AUC: {scores['td_auc']:.4f} | RMSE: {scores['rul_rmse_A']:.2f} | MAE: {scores['rul_mae_A']:.2f}"
    )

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

    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len, stride=args.rformer_win_len,
        max_patches=getattr(args, 'train_max_windows', 32),
    )
    preprocessor.fit(df_tr_oper, df_tr_spec)
    vehicles_full_train = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")

    T_list_full = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in vehicles_full_train]
    global_T_max = max(T_list_full) if T_list_full else 100.0

    # ======================================================
    # 【核心修正】计算全局分位数边界 (Quantile Binning)
    # ======================================================
    print("[Preproc] Calculating Quantile Bin Edges...")
    failure_times = [float(v['tte']) for v in vehicles_full_train if int(v.get('repair_flag', 0)) == 1]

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

    print(f"  > Global T_max: {global_T_max:.1f}")

    # ======================================================
    # 【核心修正】立即保存预处理状态 (确保评估脚本可用)
    # ======================================================
    input_dim = vehicles_full_train[0]["seq"].shape[-1]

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


    # ======================================================
    # 数据集分割与加载
    # ======================================================
    v_train, v_val_internal, _, _, _ = group_split_by_vid(vehicles_full_train, test_size=0.2, seed=args.seed)
    train_flags = np.array([int(v.get("repair_flag", 0)) for v in v_train], dtype=np.int64)
    n0, n1 = (train_flags == 0).sum(), (train_flags == 1).sum()
    weights = np.zeros_like(train_flags, dtype=np.float64)
    if n0 > 0: weights[train_flags == 0] = 1.0 / np.sqrt(n0)
    if n1 > 0: weights[train_flags == 1] = (1.0 / np.sqrt(n1)) * 3.0
    sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), len(weights))

    loader_tr = DataLoader(
        ScaniaSurvivalDataset(v_train, preprocessor, global_bin_edges, "train", T_max=global_T_max),
        batch_size=args.batch_size, collate_fn=transformer_collate_fn_surv, num_workers=args.num_workers
    )
    loader_val_int = DataLoader(
        ScaniaSurvivalDataset(v_val_internal, preprocessor, global_bin_edges, "val", T_max=global_T_max),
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
    patience = 10
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader_tr, optimizer, discrete_survival_nll, device, epoch)
        scheduler.step()

        c_index_val = evaluate_survival_metrics(model, loader_val_int, device, mode="Val")

        if c_index_val > best_cindex + 1e-4:
            best_cindex = c_index_val
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"[Save] {args.save_path}")
        else:
            no_improve += 1
            print(f"[Train] Patience {no_improve}/{patience}")
            if no_improve >= patience:
                print("Early Stopping.")
                break


    if best_cindex >= 0:
        del loader_val_int, loader_tr
        report_best_checkpoint(model, args.save_path, v_val_internal, preprocessor, global_bin_edges, device)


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