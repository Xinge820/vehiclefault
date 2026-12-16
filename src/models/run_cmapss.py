import argparse
import random
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import optim
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from types import SimpleNamespace as _SNS

# ====== 模型 ======
#from src.model import ScaniaFaultModel
#from src.ablationExp.backbone_model import ScaniaFaultModel_NumOnly as ScaniaFaultModel
from src.model_normal_expert import ScaniaFaultModel
#from src.model_pooling import ScaniaFaultModel
# ====== 数据预处理 ======
from src.data.preprocess_cmapss import preprocess_pipeline, TRAIN_UNITS, PAD_VALUE

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ==========================================================
# 1) Utils
# ==========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def nasa_score(errors: np.ndarray):
    """
    errors: e = pred - true
    return: total_score, mean_score
    """
    e = errors
    s = np.empty_like(e, dtype=np.float64)
    neg = e < 0
    s[neg] = np.exp((-e[neg]) / 13.0) - 1.0
    s[~neg] = np.exp((e[~neg]) / 10.0) - 1.0
    return float(s.sum()), float(s.mean())


# ==========================================================
# 2) Patchify + Dataset
# ==========================================================
def patchify_window(X_window: torch.Tensor, patch_len: int, pad_value: float = -99.0):
    """
    X_window: (L, C)
    return:
      X_patch: (N, C, P)
      pad_mask: (N,) bool, True 表示该 patch 全是 padding
    """
    assert X_window.dim() == 2
    L, C = X_window.shape
    P = patch_len
    N = (L + P - 1) // P
    L_pad = N * P
    pad_len = L_pad - L

    if pad_len > 0:
        pad = X_window.new_full((pad_len, C), pad_value)
        Xp = torch.cat([X_window, pad], dim=0)  # (L_pad, C)
    else:
        Xp = X_window

    # (N, P, C) -> (N, C, P)
    Xp = Xp.view(N, P, C).transpose(1, 2).contiguous()

    # patch 内每个 timestep 是否全 padding： (N,P)
    timestep_is_pad = (Xp == pad_value).all(dim=1)
    # patch 是否全 padding： (N,)
    pad_mask = timestep_is_pad.all(dim=1)

    return Xp, pad_mask


class NCMAPSSPatchDataset(Dataset):
    """
    返回：
      xb: (N, C, P)
      valid_mask: (N,) long, 1=valid, 0=pad  （关键：与模型内部 tf_mask=(padding_mask==0) 对齐）
      y: scalar RUL at window right end
      unit: int
      end_idx: int
    """

    def __init__(
            self,
            X_seq: dict,
            y_seq: dict,
            units: list,
            feat_dim: int,
            L: int,
            P: int,
            S: int = 1,
            downsample: int = 10,
            pad_value: float = -99.0,
            shuffle_windows: bool = True,
            seed: int = 42,
    ):
        self.units = [int(u) for u in units]
        self.feat_dim = int(feat_dim)

        self.L = int(L)
        self.P = int(P)
        self.S = int(S)
        self.downsample = int(downsample)
        self.pad_value = float(pad_value)

        # ---- 预下采样缓存 ----
        self.X_ds = {}
        self.y_ds = {}
        self.T_ds = {}
        for u in self.units:
            self.X_ds[u] = X_seq[u][::self.downsample].astype(np.float32)
            self.y_ds[u] = y_seq[u][::self.downsample].astype(np.float32)
            self.T_ds[u] = len(self.y_ds[u])

        # ---- 构造窗口索引 ----
        index = []
        for u in self.units:
            T = self.T_ds[u]
            for t in range(self.L - 1, T, self.S):
                start = t - self.L + 1
                end = t + 1
                index.append((u, start, end))
        self.index = np.array(index, dtype=np.int64)

        if shuffle_windows:
            rng = np.random.default_rng(seed)
            self.index = self.index[rng.permutation(len(self.index))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int):
        u, start, end = self.index[i]
        u = int(u)

        Xw = self.X_ds[u][start:end]  # (L, C)
        yw = float(self.y_ds[u][end - 1])  # scalar

        Xw_t = torch.as_tensor(Xw, dtype=torch.float32)
        Xp, pad_mask = patchify_window(Xw_t, patch_len=self.P, pad_value=self.pad_value)

        valid_mask = (~pad_mask).to(torch.long)  # (N,)

        return (
            Xp,  # (N,C,P)
            valid_mask,  # (N,) long
            torch.tensor(yw, dtype=torch.float32),
            torch.tensor(u, dtype=torch.long),
            torch.tensor(end - 1, dtype=torch.long),
        )


# ==========================================================
# 3) Train / Eval (RUL regression)
# ==========================================================
def train_one_epoch(model, loader, optimizer, device, epoch, reg_weight=0.0, max_norm=1.0):
    """
    - 主损失：RUL MSE
    - 辅助：loss_route / loss_alpha
    """
    model.train()

    meters = {
        "loss": [],
        "mse": [],
        "route_sup": [],
        "alpha_loss": [],
        "reg": [],
        "mae": [],
        "nasa_sum": [],
        "nasa_mean": [],
    }

    pbar = tqdm(loader, desc=f"Train Ep {epoch}")
    for step, (xb, maskb, yb, ub, endb) in enumerate(pbar, start=1):
        xb = xb.to(device)  # (B,N,C,P)
        maskb = maskb.to(device)  # (B,N) long 1=valid 0=pad
        yb = yb.to(device)  # (B,)

        out = model(xb, padding_mask=maskb, raw_x=xb)

        if "rul" not in out:
            raise KeyError(
                "Model output missing key 'rul'. cfg.task must be 'rul' or 'multitask' and head_rul enabled.")

        # 1) 主任务 loss
        # 1) 主任务 loss
        pred = out["rul"].view(-1)
        loss_mse = F.mse_loss(pred, yb)
        loss_mae = F.l1_loss(pred, yb)

        # NASA score (batch)
        err_np = (pred - yb).detach().cpu().numpy()
        nasa_sum_b, nasa_mean_b = nasa_score(err_np)

        # 2) 辅助 loss
        loss_route_sup = out.get("loss_route", torch.tensor(0.0, device=device))
        loss_alpha = out.get("loss_alpha", torch.tensor(0.0, device=device))

        # 3) 正则项
        # loss_reg = out.get("loss_reg", torch.tensor(0.0, device=device))

        # 4) 总 loss
        final_loss = loss_mse + 10 * loss_route_sup
        #final_loss = loss_mse

        optimizer.zero_grad(set_to_none=True)
        final_loss.backward()
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        # -------- logging --------
        meters["loss"].append(float(final_loss.item()))
        meters["mse"].append(float(loss_mse.item()))
        meters["route_sup"].append(float(loss_route_sup.item()))
        meters["alpha_loss"].append(float(loss_alpha.item()))
        meters["mae"].append(float(loss_mae.item()))
        meters["nasa_sum"].append(float(nasa_sum_b))
        meters["nasa_mean"].append(float(nasa_mean_b))
        # meters["reg"].append(float(loss_reg.item()))

        # tqdm 显示
        curr_alpha = out.get("alpha", torch.tensor([0.5], device=device)).mean().item()
        pbar.set_postfix({
            "L": f"{final_loss.item():.3f}",
            "MSE": f"{loss_mse.item():.3f}",
            "Route": f"{loss_route_sup.item():.3f}",
            "AlphaL": f"{loss_alpha.item():.3f}",
            "MAE": f"{loss_mae.item():.3f}",
            "NASAμ": f"{nasa_mean_b:.2f}",
            "AlphaV": f"{curr_alpha:.2f}",
        })

    # epoch 汇总
    return {k: float(np.mean(v)) if len(v) else 0.0 for k, v in meters.items()}


@torch.no_grad()
def eval_rul_rmse_nasa(model, loader, device, mode="val"):
    """
    返回：
      - overall(all windows): RMSE, NASA(sum/mean)
      - per-unit last-window: RMSE, NASA(sum/mean)
      - group (long/medium/short by unit id): 同上（按 last-window）
      - stages_all: 按RUL阶段的所有窗口评估
    """
    model.eval()

    all_pred, all_true, all_unit, all_end = [], [], [], []

    for xb, maskb, yb, ub, endb in tqdm(loader, desc=f"Eval {mode}"):
        xb = xb.to(device)
        maskb = maskb.to(device)
        yb = yb.to(device)

        out = model(xb, padding_mask=maskb, raw_x=xb)
        pred = out["rul"].view(-1)

        all_pred.append(pred.detach().cpu())
        all_true.append(yb.detach().cpu())
        all_unit.append(ub.detach().cpu())
        all_end.append(endb.detach().cpu())

    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()
    unit = torch.cat(all_unit).numpy().astype(int)
    endi = torch.cat(all_end).numpy().astype(int)

    # ---------- 1) overall (all windows) ----------
    err = pred - true
    rmse_all = float(np.sqrt(np.mean(err ** 2)))
    nasa_sum_all, nasa_mean_all = nasa_score(err)
    mae_all = float(np.mean(np.abs(err)))

    overall = {
        "rmse_all_windows": rmse_all,
        "mae_all_windows": mae_all,
        "nasa_sum_all_windows": nasa_sum_all,
        "nasa_mean_all_windows": nasa_mean_all,
    }

    # ---------- 2) per-unit last-window ----------
    last_pred, last_true = [], []
    units_unique = np.unique(unit)
    for u in units_unique:
        m = (unit == u)
        j = np.argmax(endi[m])
        last_pred.append(pred[m][j])
        last_true.append(true[m][j])

    last_pred = np.array(last_pred, dtype=np.float64)
    last_true = np.array(last_true, dtype=np.float64)
    err_last = last_pred - last_true

    rmse_last = float(np.sqrt(np.mean(err_last ** 2)))
    nasa_sum_last, nasa_mean_last = nasa_score(err_last)
    mae_last = float(np.mean(np.abs(err_last)))

    per_unit_last = {
        "rmse_last_window": rmse_last,
        "mae_last_window": mae_last,
        "nasa_sum_last_window": nasa_sum_last,
        "nasa_mean_last_window": nasa_mean_last,
        "n_units": int(len(units_unique)),
    }

    # ---------- 3) long/medium/short (unit id 11/15/14) ----------
    group_map = {"long": [11], "medium": [15], "short": [14]}
    groups = {}

    unit_to_last = {int(u): (float(p), float(t)) for u, p, t in zip(units_unique, last_pred, last_true)}

    for gname, ulist in group_map.items():
        pts = [unit_to_last[u] for u in ulist if u in unit_to_last]
        if len(pts) == 0:
            groups[gname] = {"rmse": None, "nasa_sum": None, "nasa_mean": None, "n": 0}
            continue
        p = np.array([x[0] for x in pts])
        t = np.array([x[1] for x in pts])
        e = p - t
        s_sum, s_mean = nasa_score(e)
        groups[gname] = {
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "nasa_sum": float(s_sum),
            "nasa_mean": float(s_mean),
            "n": int(len(pts)),
        }

    # ---------- 4) 按RUL阶段评估所有窗口 ----------
    stage_results = {}
    for stage_name, (min_rul, max_rul) in {
        "long": (80, np.inf),  # RUL > 80
        "medium": (30, 80),  # 30 < RUL <= 80
        "short": (0, 30)  # RUL <= 30
    }.items():
        mask = (true >= min_rul) & (true <= max_rul)
        if np.sum(mask) > 0:
            stage_err = pred[mask] - true[mask]
            stage_rmse = np.sqrt(np.mean(stage_err ** 2))
            stage_nasa_sum, _ = nasa_score(stage_err)
            stage_results[stage_name] = {
                "rmse": float(stage_rmse),
                "nasa_sum": float(stage_nasa_sum),
                "n_samples": int(np.sum(mask))
            }
        else:
            stage_results[stage_name] = {
                "rmse": None,
                "nasa_sum": None,
                "n_samples": 0
            }

    return {
        "overall": overall,
        "per_unit_last": per_unit_last,
        "groups": groups,
        "stages_all": stage_results
    }


# ==========================================================
# 4) Main
# ==========================================================
def main(args):
    set_seed(args.seed)
    device = torch.device(args.device)

    # ---- 1) 预处理：得到 per-unit 序列 ----
    df, feat_cols, X_final_seq, y_seq, cycle_seq, debiaser, xv_scaler = preprocess_pipeline(
        args.h5_path,
        train_units=TRAIN_UNITS,
        K=args.kmeans_k,
        subsample=args.kmeans_subsample,
        batch_size=args.kmeans_batch_size,
        min_count=args.kmeans_min_count,
        eps=1e-6,
    )

    input_dim = len(feat_cols)  # C
    all_units = sorted(X_final_seq.keys())
    print(f"所有可用单元: {all_units}")

    # ---- 2) unit-level split (N-CMAPSS DS-02标准划分) ----
    # 训练集: 4个单元
    train_units = [2, 5, 10, 16]
    # 验证集: 2个单元 (完全独立，不用于训练)
    val_units = [18, 20]
    # 测试集: 3个单元 (文献标准测试集)
    test_units = [11, 14, 15]

    print(f"训练单元: {train_units}")
    print(f"验证单元: {val_units}")
    print(f"测试单元: {test_units}")

    tr_units = train_units
    va_units = val_units
    te_units = test_units

    # ---- 3) Dataset / Loader ----
    ds_tr = NCMAPSSPatchDataset(
        X_seq=X_final_seq,
        y_seq=y_seq,
        units=tr_units,
        feat_dim=input_dim,
        L=args.win_len,
        P=args.patch_len,
        S=args.win_stride,
        downsample=args.downsample,
        pad_value=PAD_VALUE,
        shuffle_windows=True,
        seed=args.seed,
    )
    ds_va = NCMAPSSPatchDataset(
        X_seq=X_final_seq,
        y_seq=y_seq,
        units=va_units,
        feat_dim=input_dim,
        L=args.win_len,
        P=args.patch_len,
        S=args.win_stride,
        downsample=args.downsample,
        pad_value=PAD_VALUE,
        shuffle_windows=False,
        seed=args.seed,
    )

    # ---- Test set (paper fixed) ----
    ds_te = NCMAPSSPatchDataset(
        X_seq=X_final_seq,
        y_seq=y_seq,
        units=te_units,
        feat_dim=input_dim,
        L=args.win_len,
        P=args.patch_len,
        S=args.win_stride,
        downsample=args.downsample,
        pad_value=PAD_VALUE,
        shuffle_windows=False,
        seed=args.seed,
    )

    loader_te = DataLoader(
        ds_te,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    loader_tr = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=False,  # 已经在 dataset 内部 shuffle_windows 过
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    loader_va = DataLoader(
        ds_va,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"训练集: {len(ds_tr)} 个窗口，{len(tr_units)} 个单元")
    print(f"验证集: {len(ds_va)} 个窗口，{len(va_units)} 个单元")
    print(f"测试集: {len(ds_te)} 个窗口，{len(te_units)} 个单元")

    # ---- 4) 构建模型 cfg ----
    bge_cfg = _SNS(
        model=args.bge_model,
        reprog_heads=args.reprog_heads,
        reprog_dropout=args.reprog_dropout,
        router_scale=args.router_scale,
        num_experts=args.num_experts,
        teacher_thr={
            "instab_thr": args.instab_thr,
            "wear_thr": args.wear_thr,
        },
        w_dim=args.w_dim,
        pad_value=PAD_VALUE,
        tail_ratio=args.tail_ratio,
        q_instab=args.q_instab,
        q_wear=args.q_wear,
    )

    cfg = _SNS(
        task="rul",
        patch_len=args.patch_len,
        input_channels=input_dim,
        d_model=args.rformer_dim,
        nhead=args.rformer_head,
        num_layers=args.rformer_layer,
        num_experts=args.num_experts,
        moe_hidden=args.moe_hidden,
        moe_out=args.moe_out,
        moe_layers=args.moe_layers,
        moe_dropout=args.moe_dropout,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        bge_cfg=bge_cfg,
    )

    model = ScaniaFaultModel(cfg).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ---- 5) optimizer ----
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ---- 6) Training loop ----
    best_val_rmse = float('inf')
    best_test_rmse = float('inf')
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        # 训练一个epoch
        logs = train_one_epoch(model, loader_tr, optimizer, device, epoch)

        # 验证集评估
        val_results = eval_rul_rmse_nasa(model, loader_va, device, mode="val")
        # 测试集评估
        test_results = eval_rul_rmse_nasa(model, loader_te, device, mode="test")

        # 打印训练指标
        print(f"\n{'=' * 60}")
        print(f"[Ep {epoch}] Train MSE={logs['mse']:.4f}")
        print(f"{'=' * 60}")

        # 验证集详细指标
        print(f"[Val overall/all-windows] "
              f"RMSE={val_results['overall']['rmse_all_windows']:.2f} "
              f"MAE={val_results['overall']['mae_all_windows']:.2f} "
              f"NASA(sum)={val_results['overall']['nasa_sum_all_windows']:.0f} "
              f"NASA(mean)={val_results['overall']['nasa_mean_all_windows']:.2f}")

        print(f"[Val per-unit/last-window] "
              f"RMSE={val_results['per_unit_last']['rmse_last_window']:.2f} "
              f"MAE={val_results['per_unit_last']['mae_last_window']:.2f} "
              f"NASA(sum)={val_results['per_unit_last']['nasa_sum_last_window']:.2f} "
              f"NASA(mean)={val_results['per_unit_last']['nasa_mean_last_window']:.2f} "
              f"n_units={val_results['per_unit_last']['n_units']}")

        # 验证集按RUL阶段评估
        print("[Val stages/all-windows]")
        for stage in ['long', 'medium', 'short']:
            info = val_results['stages_all'][stage]
            if info['n_samples'] > 0:
                print(f"  {stage:6s}: RMSE={info['rmse']:.2f} NASA={info['nasa_sum']:.0f} n={info['n_samples']}")

        # 测试集指标
        print(f"\n[Test overall/all-windows] "
              f"RMSE={test_results['overall']['rmse_all_windows']:.2f} "
              f"NASA(sum)={test_results['overall']['nasa_sum_all_windows']:.0f}")

        print(f"[Test per-unit/last-window] "
              f"RMSE={test_results['per_unit_last']['rmse_last_window']:.2f} "
              f"NASA(sum)={test_results['per_unit_last']['nasa_sum_last_window']:.2f} "
              f"n_units={test_results['per_unit_last']['n_units']}")

        # 早停判断：使用整体所有窗口的RMSE
        current_val_rmse = val_results['overall']['rmse_all_windows']
        current_test_rmse = test_results['overall']['rmse_all_windows']

        if current_val_rmse < best_val_rmse - 0.01:  # 需要显著提升
            best_val_rmse = current_val_rmse
            best_test_rmse = current_test_rmse
            best_epoch = epoch
            no_improve = 0

            # 保存最佳模型
            os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': best_val_rmse,
                'test_rmse': best_test_rmse,
                'val_nasa': val_results['overall']['nasa_sum_all_windows'],
                'test_nasa': test_results['overall']['nasa_sum_all_windows'],
                'config': cfg,
            }, args.save_path)

            print(f"\nNew Best Model (Epoch {epoch}):")
            print(f"   Val RMSE: {best_val_rmse:.2f}")
            print(f"   Test RMSE: {best_test_rmse:.2f}")
            print(f"   Model saved to {args.save_path}")
        else:
            no_improve += 1
            print(
                f"\nNo improvement for {no_improve} epochs (Best Val RMSE={best_val_rmse:.2f} at epoch {best_epoch})")

        # 检查早停条件
        if no_improve >= args.patience:
            print(f"\n Early stopping triggered after {epoch} epochs")
            print(f"Best model: epoch {best_epoch}, Val RMSE={best_val_rmse:.2f}, Test RMSE={best_test_rmse:.2f}")
            break

    print(f"\n{'=' * 60}")
    print("Training completed!")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation RMSE: {best_val_rmse:.2f}")
    print(f"Corresponding test RMSE: {best_test_rmse:.2f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="rul")

    # ---- Data ----
    p.add_argument("--h5_path", type=str, required=True)
    p.add_argument("--val_ratio", type=float, default=0.2)

    # ---- Window / Patch ----
    p.add_argument("--downsample", type=int, default=10)  # 1Hz->0.1Hz
    p.add_argument("--win_len", type=int, default=50)  # L (downsampled)
    p.add_argument("--win_stride", type=int, default=1)  # S (downsampled)
    p.add_argument("--patch_len", type=int, default=10)  # P

    # ---- Train ----
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", type=str, default="checkpoints/ncmapss_best.pt")
    p.add_argument("--patience", type=int, default=10)

    # ---- KMeans debias params ----
    p.add_argument("--kmeans_k", type=int, default=20)
    p.add_argument("--kmeans_subsample", type=int, default=300_000)
    p.add_argument("--kmeans_batch_size", type=int, default=4096)
    p.add_argument("--kmeans_min_count", type=int, default=2000)

    # ---- Model params (RFormer/MoE) ----
    p.add_argument("--rformer_dim", type=int, default=128)
    p.add_argument("--rformer_head", type=int, default=4)
    p.add_argument("--rformer_layer", type=int, default=2)
    p.add_argument("--num_experts", type=int, default=3)
    p.add_argument("--moe_hidden", type=int, default=512)
    p.add_argument("--moe_out", type=int, default=128)
    p.add_argument("--moe_layers", type=int, default=2)
    p.add_argument("--moe_dropout", type=float, default=0.1)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)

    # ---- BGE / Router params ----
    p.add_argument("--bge_model", type=str, default="BAAI/bge-m3")
    p.add_argument("--reprog_heads", type=int, default=4)
    p.add_argument("--reprog_dropout", type=float, default=0.1)
    p.add_argument("--router_scale", type=float, default=20.0)

    # ---- Teacher stats params (N-CMAPSS generic) ----
    p.add_argument("--w_dim", type=int, default=4)  # N-CMAPSS 工况维数
    p.add_argument("--tail_ratio", type=float, default=0.3)  # tail 占比
    p.add_argument("--instab_thr", type=float, default=0.0)  # 0.0 表示你想用 quantile fallback 就把它设成 0 并在 encoder 里处理
    p.add_argument("--wear_thr", type=float, default=0.0)
    p.add_argument("--q_instab", type=float, default=0.90)
    p.add_argument("--q_wear", type=float, default=0.90)

    args = p.parse_args()
    main(args)