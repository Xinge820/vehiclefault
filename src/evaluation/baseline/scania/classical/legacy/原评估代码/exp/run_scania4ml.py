# run_scania4ml.py
# 机器学习基线脚本：RSF (Random Survival Forest) 生存分析（快照特征）

from __future__ import annotations

import argparse
import os
import random

from models.ssvm import SurvivalSVM
from models.GBSA import GradientBoostingSurvival

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
import joblib

# 只调用你封装好的预处理器
from data_provider.preprocess_scania4class import ScaniaTransformerPreprocessor
from models.rsf import RandomSurvivalForest

PAD_VALUE = -99.0


# ==========================================================
# 1. Utilities
# ==========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================
# 2. Dataset（输出 patch 序列 + mask + (time,event)）
# ==========================================================
class ScaniaSurvivalDataset(Dataset):
    def __init__(
        self,
        vehicles_list,
        num_surv_bins: int,
        preprocessor: ScaniaTransformerPreprocessor,
        mode: str = "train",
        T_max: float | None = None,
    ):
        self.items = []
        self.num_bins = int(num_surv_bins)
        self.mode = str(mode)

        if T_max is None:
            raise ValueError("T_max must be provided.")
        self.T_max = float(T_max)

        # 每个数据集共享同一套 bin_edges
        self.bin_edges = np.linspace(0.0, self.T_max, self.num_bins + 1).astype(np.float32)

        for v in vehicles_list:
            seq = v["seq"]
            T_obs = int(v.get("T_observed", len(seq)))

            repair_flag = int(v.get("repair_flag", 0))
            tte = v.get("tte", None)

            # 对齐：Y 不看 repair_flag，delta 看 repair_flag
            Y = float(tte) if tte is not None else float(T_obs)
            delta = 1.0 if repair_flag == 1 else 0.0

            # 下界=1，上界=T_max
            Y_clip = max(1.0, min(Y, self.T_max))
            time_idx = int(np.digitize(Y_clip, self.bin_edges) - 1)
            time_idx = int(np.clip(time_idx, 0, self.num_bins - 1))

            # build_patches 输出: X_np [N, C, P], M_v [N]
            X_np, M_v = preprocessor.build_patches(seq)
            if X_np.ndim != 3:
                raise RuntimeError(f"Expected build_patches to return [N,C,P], got {X_np.shape}")
            Np, Cn, Pn = X_np.shape

            # 把 PAD_VALUE -> 0（不做数值防护，只是对齐 padding 语义）
            inner_pad = (X_np == PAD_VALUE)
            if inner_pad.any():
                X_np = X_np.copy()
                X_np[inner_pad] = 0.0

            # pad_patch: 该 patch 是否全 padding（此时等价于全 0）
            pad_patch = np.all(X_np == 0.0, axis=(1, 2))

            # mask：1=valid, 0=pad
            if M_v is None:
                M_v = (~pad_patch).astype(np.int64)
            else:
                M_v = np.asarray(M_v).astype(np.int64).reshape(-1)
                if M_v.shape[0] != Np:
                    raise RuntimeError(f"Expected M_v to be [N], got {M_v.shape} for N={Np}")
                M_v = (~pad_patch).astype(np.int64)

            # 展平每个 patch 的 (C,P) -> feature 维，得到 [N, C_flat]
            X_np = X_np.reshape(Np, Cn * Pn)

            # pad 的 patch 置 0，保证不“误用”
            if (M_v == 0).any():
                X_np[M_v == 0, :] = 0.0

            self.items.append(
                (
                    torch.from_numpy(X_np.astype(np.float32)),  # X: [L, C_flat]
                    torch.from_numpy(M_v.astype(np.int64)),     # M: [L]
                    torch.tensor(time_idx, dtype=torch.long),   # T_idx
                    torch.tensor(delta, dtype=torch.float32),   # delta
                    torch.tensor(int(v.get("vid", 0)), dtype=torch.long),
                    torch.tensor(Y, dtype=torch.float32),       # continuous time label
                )
            )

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
        torch.stack(Y).float(),
    )


# ==========================================================
# 3. RSF: tabularization（Last-snapshot baseline）
# ==========================================================
def dataset_to_tabular(loader):
    """
    目标：得到“某一时刻的状态”(213维)，而不是整个 patch(3408维)

    loader 每个 batch 返回 6 项：
        X, M, T_idx, delta, vid, Y

    其中：
        X: (B, L, 3408)     这里 3408 = 213 * 16 (Cn * patch_len)
        M: (B, L)           patch mask (1=valid, 0=pad)
        delta: (B,)         event (1=发生事件, 0=删失)
        Y: (B,)             continuous time

    输出（last-snapshot@time-step）：
        X_all: (N, 213)     # 取最后一个有效 patch 内的最后一个时间步
        T_all: (N,)
        E_all: (N,)
    """
    X_list, T_list, E_list = [], [], []

    # 这两个数最好与你的配置一致：patch_len = args.rformer_win_len
    patch_len = 16
    Cn = 213  # 每个时间步的特征维度

    for batch in tqdm(loader, desc="Tabularizing"):
        X, M, _, delta, _, Y = batch

        X_np = X.detach().cpu().numpy().astype(np.float32)      # (B, L, 3408)
        M_np = M.detach().cpu().numpy().astype(np.int64)        # (B, L)
        E_np = delta.detach().cpu().numpy().astype(np.float32)  # (B,)
        T_np = Y.detach().cpu().numpy().astype(np.float32)      # (B,)

        B, L, D = X_np.shape  # D 应该是 3408

        # last valid patch -> reshape -> take last time step
        for b in range(B):
            valid = np.where(M_np[b] == 1)[0]
            snap_idx = int(valid[-1]) if valid.size > 0 else (L - 1)

            # (3408,) -> (213, 16)
            x_patch = X_np[b, snap_idx, :].reshape(Cn, patch_len)

            # 取 patch 内最后一个时间步：得到 (213,)
            x_t = x_patch[:, -1]
            x_t[0] = 0.0
            x_t[1] = 0.0

            X_list.append(x_t)
            E_list.append(E_np[b])
            T_list.append(T_np[b])

    X_all = np.stack(X_list, axis=0).astype(np.float32)  # (N, 213)
    T_all = np.asarray(T_list, dtype=np.float32)         # (N,)
    E_all = np.asarray(E_list, dtype=np.float32)         # (N,)

    return X_all, T_all, E_all


def manual_c_index(risks, times, events, max_pairs_n=5000, seed=0):
    risks = np.asarray(risks).reshape(-1)
    times = np.asarray(times).reshape(-1)
    events = np.asarray(events).reshape(-1)

    n_total = len(risks)
    if n_total > max_pairs_n:
        rng = np.random.RandomState(seed)
        idx = rng.choice(n_total, max_pairs_n, replace=False)
        risks, times, events = risks[idx], times[idx], events[idx]

    n = len(risks)
    num, den = 0.0, 0.0
    for i in range(n):
        if events[i] == 0:
            continue
        for j in range(n):
            if times[j] > times[i]:
                den += 1.0
                if risks[i] > risks[j]:
                    num += 1.0
                elif risks[i] == risks[j]:
                    num += 0.5
    return num / den if den > 0 else 0.0



def train_eval_rsf(args, loader_tr, loader_val_int):
    print("\n[RSF] Preparing Data...")

    print("[Train Data]")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    print("X_tr shape:", X_tr.shape)

    print("[Val Data]")
    #X_val, T_val, E_val = dataset_to_tabular(loader_val_int.dataset)
    X_val, T_val, E_val = dataset_to_tabular(loader_val_int)

    print(f"  > Train shape: {X_tr.shape}")

    event_ratio = E_tr.sum() / len(E_tr)
    print(f"  > Train Event Ratio (After Sampling): {event_ratio:.4f}")

    print(f"[RSF] Initializing Model (Trees={args.rsf_trees})...")
    rsf = RandomSurvivalForest(
        n_estimators=args.rsf_trees,
        min_samples_split=args.rsf_min_samples_split,
        min_samples_leaf=args.rsf_min_samples_leaf,
        max_features=args.rsf_max_features,
        n_jobs=args.rsf_n_jobs,
        random_state=args.seed,
    )

    print("[RSF] Fitting...")
    rsf.fit(X_tr, T_tr, E_tr)
    print("[RSF] Fit Complete.")

    pred_tr = rsf.predict_risk(X_tr)
    pred_val = rsf.predict_risk(X_val)

    c_train = manual_c_index(pred_tr, T_tr, E_tr)
    c_val = manual_c_index(pred_val, T_val, E_val)

    rng = np.random.RandomState(0)
    c_shuffle = manual_c_index(rng.permutation(pred_val), T_val, E_val, seed=0)
    print("C-index (shuffled risk) =", c_shuffle)


    print("-" * 30)
    print("[RSF Metrics]")
    print(f"  > Train C-index: {c_train:.4f}")
    print(f"  > Val   C-index: {c_val:.4f}")
    print("-" * 30)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".rsf")
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        joblib.dump(rsf, save_name)
        print(f"[RSF] Model saved to {save_name}")

def train_eval_ssvm(args, loader_tr, loader_val_int):
    print("\n[SSVM] Preparing Data...")

    print("[Train Data]")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)

    print("[Val Data]")
    X_val, T_val, E_val = dataset_to_tabular(loader_val_int)

    print(f"  > Train shape: {X_tr.shape}")
    event_ratio = E_tr.sum() / len(E_tr)
    print(f"  > Train Event Ratio (After Sampling): {event_ratio:.4f}")

    print(f"[SSVM] Initializing Model (alpha={args.ssvm_alpha}, rank_ratio={args.ssvm_rank_ratio})...")
    ssvm = SurvivalSVM(
        alpha=args.ssvm_alpha,
        rank_ratio=args.ssvm_rank_ratio,
        fit_intercept=args.ssvm_fit_intercept,
        max_iter=args.ssvm_max_iter,
        tol=args.ssvm_tol if args.ssvm_tol > 0 else None,
        random_state=args.seed,
        verbose=args.ssvm_verbose,
    )

    print("[SSVM] Fitting...")
    ssvm.fit(X_tr, T_tr, E_tr)
    print("[SSVM] Fit Complete.")

    pred_tr = ssvm.predict_risk(X_tr, mode="neg_rank")  # 风险越大越早坏
    pred_val = ssvm.predict_risk(X_val, mode="neg_rank")

    c_train = manual_c_index(pred_tr, T_tr, E_tr, seed=args.seed)
    c_val = manual_c_index(pred_val, T_val, E_val, seed=args.seed)

    print("-" * 30)
    print("[SSVM Metrics]")
    print(f"  > Train C-index: {c_train:.4f}")
    print(f"  > Val   C-index: {c_val:.4f}")
    print("-" * 30)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".ssvm")
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        joblib.dump(ssvm, save_name)
        print(f"[SSVM] Model saved to {save_name}")

def train_eval_gbsa(args, loader_tr, loader_val_int):

    print("\n[GBSA] Preparing Data...")

    print("[Train Data]")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)

    print("[Val Data]")
    X_val, T_val, E_val = dataset_to_tabular(loader_val_int)

    print(f"  > Train shape: {X_tr.shape}")
    event_ratio = E_tr.sum() / len(E_tr)
    print(f"  > Train Event Ratio (After Sampling): {event_ratio:.4f}")

    print(f"[GBSA] Initializing Model (Trees={args.gbsa_trees}, lr={args.gbsa_lr})...")
    gbsa = GradientBoostingSurvival(
        loss=args.gbsa_loss,  # 一般就用 'coxph'
        n_estimators=args.gbsa_trees,
        learning_rate=args.gbsa_lr,
        max_depth=args.gbsa_max_depth,
        subsample=args.gbsa_subsample,
        min_samples_split=args.gbsa_min_samples_split,
        min_samples_leaf=args.gbsa_min_samples_leaf,
        max_features=args.gbsa_max_features,
        random_state=args.seed,
        verbose=args.gbsa_verbose,
    )

    print("[GBSA] Fitting...")
    gbsa.fit(X_tr, T_tr, E_tr)
    print("[GBSA] Fit Complete.")

    # CoxPH 风格下 predict_risk 一般 raw 就行；你 wrapper 若是 exp/raw 都可
    pred_tr = gbsa.predict_risk(X_tr, mode=args.gbsa_risk_mode)
    pred_val = gbsa.predict_risk(X_val, mode=args.gbsa_risk_mode)

    c_train = manual_c_index(pred_tr, T_tr, E_tr, seed=args.seed)
    c_val = manual_c_index(pred_val, T_val, E_val, seed=args.seed)
    c2_val = manual_c_index(-pred_val, T_val, E_val, seed=args.seed)

    print("-" * 30)
    print("[GBSA Metrics]")
    print(f"  > Train C-index: {c_train:.4f}")
    print(f"  > Val   C-index: {c_val:.4f}")

    print(f"  > negative Val   C-index: {c2_val:.4f}")
    print("-" * 30)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".gbsa")
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        joblib.dump(gbsa, save_name)
        print(f"[GBSA] Model saved to {save_name}")

# ==========================================================
# 4. Main (RSF only)
# ==========================================================
def main(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    print("[Data] Loading CSVs...")
    df_tr_oper = pd.read_csv(args.train_oper)
    df_tr_tte = pd.read_csv(args.train_tte)
    df_tr_spec = pd.read_csv(args.train_spec)
    df_va_oper = pd.read_csv(args.val_oper)
    df_va_spec = pd.read_csv(args.val_spec)
    df_va_labels = pd.read_csv(args.val_labels)
    df_te_oper = pd.read_csv(args.test_oper)
    df_te_spec = pd.read_csv(args.test_spec)
    df_te_labels = pd.read_csv(args.test_labels)

    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len,
        stride=args.rformer_win_len,
        max_patches=32,
    )
    preprocessor.fit(df_tr_oper, df_tr_spec)

    print("[Data] Building Sequences...")
    v_train_full = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")

    # 防止泄露：按 vehicle_id 切分训练集内部验证
    print("[Data] Splitting by Vehicle ID (Group Split)...")
    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)

    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val_int = [v for v in v_train_full if v["vid"] in val_vids]

    print(f"  > Total Trucks: {len(all_vids)}")
    print(f"  > Train Trucks: {len(train_vids)} | Samples: {len(v_tr)}")
    print(f"  > Val   Trucks: {len(val_vids)}   | Samples: {len(v_val_int)}")

    # T_max：训练集里 tte 存在就用 tte，否则用 T_observed/len(seq)
    T_list = [float(v.get("tte", v.get("T_observed", len(v["seq"])))) for v in v_train_full]
    global_T_max = float(max(T_list)) if T_list else 100.0
    print(f"[Config] T_max: {global_T_max:.1f}, num_surv_bins={args.num_surv_bins}, win_len={args.rformer_win_len}")

    def create_loader(v_list, mode, sampler=None):
        ds = ScaniaSurvivalDataset(
            v_list,
            num_surv_bins=args.num_surv_bins,
            preprocessor=preprocessor,
            mode=mode,
            T_max=global_T_max,
        )
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=(sampler is None and mode == "train"),
            collate_fn=transformer_collate_fn_surv,
            num_workers=args.num_workers,
            drop_last=False,
        )

    # Weighted sampler（只对 train；验证不采样）
    train_flags = np.array([int(v.get("repair_flag", 0)) for v in v_tr], dtype=np.int64)
    weights = np.ones_like(train_flags, dtype=np.float32)
    if (train_flags == 1).sum() > 0:
        weights[train_flags == 1] *= float(args.pos_weight)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)

    loader_tr = create_loader(v_tr, "train", sampler=sampler)
    loader_val_int = create_loader(v_val_int, "val", sampler=None)

    # 选择模型
    if args.run_rsf:
        print("[Model] Running RSF (Random Survival Forest) baseline")
        train_eval_rsf(args, loader_tr, loader_val_int)

    if args.run_ssvm:
        print("[Model] Running SSVM (FastSurvivalSVM) baseline")
        train_eval_ssvm(args, loader_tr, loader_val_int)

    if args.run_gbsa:
        print("[Model] Running GBSA (GradientBoostingSurvivalAnalysis) baseline")
        train_eval_gbsa(args, loader_tr, loader_val_int)


    if args.save_path:
        prep_path = os.path.join(os.path.dirname(args.save_path), "preprocessor.pkl")
        joblib.dump(preprocessor, prep_path)
        print(f"[Deploy] Preprocessor saved to {prep_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    # Paths
    p.add_argument("--train_oper", type=str, required=True)
    p.add_argument("--train_tte", type=str, required=True)
    p.add_argument("--train_spec", type=str, required=True)
    p.add_argument("--val_oper", type=str, required=True)
    p.add_argument("--val_spec", type=str, required=True)
    p.add_argument("--val_labels", type=str, required=True)
    p.add_argument("--test_oper", type=str, required=True)
    p.add_argument("--test_spec", type=str, required=True)
    p.add_argument("--test_labels", type=str, required=True)
    p.add_argument("--save_path", type=str, default="checkpoints/scania_best.pt")

    # Loader / env
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)

    # Survival / patching
    p.add_argument("--num_surv_bins", type=int, default=30)
    p.add_argument("--rformer_win_len", type=int, default=16)

    # Sampling
    p.add_argument("--pos_weight", type=float, default=3.0,
                   help="Positive event oversampling weight for WeightedRandomSampler.")

    # RSF Params
    p.add_argument("--rsf_trees", type=int, default=500)
    p.add_argument("--rsf_min_samples_leaf", type=int, default=5)
    p.add_argument("--rsf_min_samples_split", type=int, default=15)
    p.add_argument("--rsf_max_features", type=str, default="sqrt")
    p.add_argument("--rsf_n_jobs", type=int, default=-1)

    # Which baselines to run
    p.add_argument("--run_rsf", action="store_true", default=False)
    p.add_argument("--run_ssvm", action="store_true", default=False)
    p.add_argument("--run_gbsa", action="store_true", default=False)

    # SSVM Params
    p.add_argument("--ssvm_alpha", type=float, default=1.0)
    p.add_argument("--ssvm_rank_ratio", type=float, default=1.0)
    p.add_argument("--ssvm_fit_intercept", action="store_true", default=False)
    p.add_argument("--ssvm_max_iter", type=int, default=50)
    p.add_argument("--ssvm_tol", type=float, default=1e-5)   # <=0 表示 None
    p.add_argument("--ssvm_verbose", action="store_true", default=False)

    # GBSA Params (GBDT survival in sksurv)
    p.add_argument("--gbsa_loss", type=str, default="coxph")  # 建议就用 coxph
    p.add_argument("--gbsa_trees", type=int, default=800)
    p.add_argument("--gbsa_lr", type=float, default=0.03)
    p.add_argument("--gbsa_max_depth", type=int, default=3)
    p.add_argument("--gbsa_subsample", type=float, default=0.8)
    p.add_argument("--gbsa_min_samples_leaf", type=int, default=5)
    p.add_argument("--gbsa_min_samples_split", type=int, default=15)
    p.add_argument("--gbsa_max_features", type=str, default=None)  # "sqrt"/"log2"/None
    p.add_argument("--gbsa_risk_mode", type=str, default="raw")    # 取决于你 wrapper 支持 raw/exp
    p.add_argument("--gbsa_verbose", type=int, default=0)


    args = p.parse_args()
    main(args)