# run_scania4ml.py
# 机器学习基线脚本：RSF / SSVM / GBSA (Random representative readout snapshot)

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
import joblib

from data_provider.preprocess_scania4class import ScaniaTransformerPreprocessor
from models.rsf import RandomSurvivalForest
from models.ssvm import SurvivalSVM
from models.GBSA import GradientBoostingSurvival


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
# 2. Random representative readout snapshot Dataset
# ==========================================================
class ScaniaReadoutSnapshotDataset(Dataset):
    """
    每辆车随机抽一个 readout 时刻，构造 snapshot 样本：

        X     = seq[j] (213维某一时刻状态)
        event = repair_flag (1=事件发生,0=删失)
        T     = tte - t_readout        (repair=1)
              = t_last_obs - t_readout (repair=0)

    """
    def __init__(self, vehicles_list, *, seed=42):
        rng = np.random.RandomState(seed)

        self.X = []
        self.E = []
        self.T = []
        self.vid = []
        self.t_readout = []  # 调试用

        for v in vehicles_list:
            seq = v["seq"]               # (T, 213)
            time_raw = v["time_raw"]     # (T,)
            if len(time_raw) == 0:
                continue

            j = rng.randint(0, len(time_raw))   # 随机 readout index
            t_r = float(time_raw[j])
            t_last = float(time_raw[-1])

            repair_flag = int(v.get("repair_flag", 0))
            event = 1.0 if repair_flag == 1 else 0.0

            if repair_flag == 1:
                tte = float(v["tte"])
                T_remain = tte - t_r
            else:
                T_remain = t_last - t_r

            # 避免 0/负数
            if T_remain <= 0:
                T_remain = 1.0

            x = seq[j].astype(np.float32)  # (213,)

            self.X.append(x)
            self.E.append(event)
            self.T.append(float(T_remain))
            self.vid.append(int(v.get("vid", 0)))
            self.t_readout.append(t_r)

        self.X = np.asarray(self.X, dtype=np.float32)
        self.E = np.asarray(self.E, dtype=np.float32)
        self.T = np.asarray(self.T, dtype=np.float32)
        self.vid = np.asarray(self.vid, dtype=np.int64)
        self.t_readout = np.asarray(self.t_readout, dtype=np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),                      # (213,)
            torch.tensor(self.E[idx], dtype=torch.float32),     # ()
            torch.tensor(self.T[idx], dtype=torch.float32),     # ()
            torch.tensor(self.vid[idx], dtype=torch.long),      # ()
            torch.tensor(self.t_readout[idx], dtype=torch.float32),  # ()
        )


def collate_snapshot(batch):
    X, E, T, V, TR = zip(*batch)
    return (
        torch.stack(X).float(),     # (B,213)
        torch.stack(E).float(),     # (B,)
        torch.stack(T).float(),     # (B,)
        torch.stack(V).long(),      # (B,)
        torch.stack(TR).float(),    # (B,)
    )


def dataset_to_tabular(loader):
    """把 snapshot loader 转成 sklearn/sksurv 需要的 numpy tabular：X(N,D), T(N), E(N)"""
    X_list, T_list, E_list = [], [], []
    for X, E, T, _, _ in tqdm(loader, desc="Tabularizing"):
        X_list.append(X.detach().cpu().numpy().astype(np.float32))
        E_list.append(E.detach().cpu().numpy().astype(np.float32))
        T_list.append(T.detach().cpu().numpy().astype(np.float32))

    X_all = np.concatenate(X_list, axis=0)
    E_all = np.concatenate(E_list, axis=0)
    T_all = np.concatenate(T_list, axis=0)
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


# ==========================================================
# 3. Train / Eval
# ==========================================================
def eval_common(name, pred_tr, T_tr, E_tr, pred_val, T_val, E_val, seed=0):
    c_train = manual_c_index(pred_tr, T_tr, E_tr, seed=seed)
    c_val = manual_c_index(pred_val, T_val, E_val, seed=seed)

    rng = np.random.RandomState(0)
    c_shuffle = manual_c_index(rng.permutation(pred_val), T_val, E_val, seed=0)

    print(f"-" * 30)
    print(f"[{name} Metrics]")
    print(f"  > Train C-index: {c_train:.4f}")
    print(f"  > Val   C-index: {c_val:.4f}")
    print(f"  > Val C-index (shuffled risk): {c_shuffle:.4f}")
    print(f"-" * 30)
    return c_train, c_val, c_shuffle


def train_eval_rsf(args, loader_tr, loader_val):
    print("\n[RSF] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    print(f"  > Train shape: {X_tr.shape}")
    print(f"  > Train Event Ratio: {E_tr.mean():.4f}")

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
    eval_common("RSF", pred_tr, T_tr, E_tr, pred_val, T_val, E_val, seed=args.seed)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".rsf")
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        joblib.dump(rsf, save_name)
        print(f"[RSF] Model saved to {save_name}")


def train_eval_ssvm(args, loader_tr, loader_val):
    print("\n[SSVM] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    print(f"  > Train shape: {X_tr.shape}")
    print(f"  > Train Event Ratio: {E_tr.mean():.4f}")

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

    pred_tr = ssvm.predict_risk(X_tr, mode="neg_rank")
    pred_val = ssvm.predict_risk(X_val, mode="neg_rank")
    eval_common("SSVM", -pred_tr, T_tr, E_tr, -pred_val, T_val, E_val, seed=args.seed)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".ssvm")
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        joblib.dump(ssvm, save_name)
        print(f"[SSVM] Model saved to {save_name}")


def train_eval_gbsa(args, loader_tr, loader_val):
    print("\n[GBSA] Preparing Data...")
    X_tr, T_tr, E_tr = dataset_to_tabular(loader_tr)
    X_val, T_val, E_val = dataset_to_tabular(loader_val)

    print(f"  > Train shape: {X_tr.shape}")
    print(f"  > Train Event Ratio: {E_tr.mean():.4f}")

    gbsa = GradientBoostingSurvival(
        loss=args.gbsa_loss,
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

    pred_tr = gbsa.predict_risk(X_tr, mode=args.gbsa_risk_mode)
    pred_val = gbsa.predict_risk(X_val, mode=args.gbsa_risk_mode)
    eval_common("GBSA", pred_tr, T_tr, E_tr, pred_val, T_val, E_val, seed=args.seed)

    if args.save_path:
        save_name = args.save_path.replace(".pt", ".gbsa")
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        joblib.dump(gbsa, save_name)
        print(f"[GBSA] Model saved to {save_name}")


# ==========================================================
# 4. Main
# ==========================================================
def main(args):
    set_seed(args.seed)

    print("[Data] Loading CSVs...")
    df_tr_oper = pd.read_csv(args.train_oper)
    df_tr_tte = pd.read_csv(args.train_tte)
    df_tr_spec = pd.read_csv(args.train_spec)

    preprocessor = ScaniaTransformerPreprocessor(
        patch_len=args.rformer_win_len,
        stride=args.rformer_win_len,
        max_patches=32,
    )
    preprocessor.fit(df_tr_oper, df_tr_spec)

    print("[Data] Building Sequences...")
    v_train_full = preprocessor.build_vehicle_sequences(df_tr_oper, df_tr_spec, df_tr_tte, mode="train")

    print("[Data] Splitting by Vehicle ID (Group Split)...")
    all_vids = list({v["vid"] for v in v_train_full})
    train_vids, val_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)

    v_tr = [v for v in v_train_full if v["vid"] in train_vids]
    v_val = [v for v in v_train_full if v["vid"] in val_vids]

    print(f"  > Total Trucks: {len(all_vids)}")
    print(f"  > Train Trucks: {len(train_vids)} | Samples: {len(v_tr)}")
    print(f"  > Val   Trucks: {len(val_vids)}   | Samples: {len(v_val)}")

    # Snapshot loader：训练/验证各自独立随机抽 readout（用不同 seed 可进一步避免“同index”）
    ds_tr = ScaniaReadoutSnapshotDataset(v_tr, seed=args.seed)
    ds_va = ScaniaReadoutSnapshotDataset(v_val, seed=args.seed + 1)

    loader_tr = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=collate_snapshot,
    )
    loader_va = DataLoader(
        ds_va,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=collate_snapshot,
    )

    if args.run_rsf:
        print("[Model] Running RSF baseline")
        train_eval_rsf(args, loader_tr, loader_va)

    if args.run_ssvm:
        print("[Model] Running SSVM baseline")
        train_eval_ssvm(args, loader_tr, loader_va)

    if args.run_gbsa:
        print("[Model] Running GBSA baseline")
        train_eval_gbsa(args, loader_tr, loader_va)

    if args.save_path:
        prep_path = os.path.join(os.path.dirname(args.save_path), "preprocessor.pkl")
        joblib.dump(preprocessor, prep_path)
        print(f"[Deploy] Preprocessor saved to {prep_path}")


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
    p.add_argument("--run_rsf", action="store_true", default=False)
    p.add_argument("--run_ssvm", action="store_true", default=False)
    p.add_argument("--run_gbsa", action="store_true", default=False)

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
    p.add_argument("--gbsa_verbose", type=int, default=1)

    args = p.parse_args()
    main(args)
