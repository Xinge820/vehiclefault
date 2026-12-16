import torch
import torch.nn.functional as F

__all__ = [
    "_default_cost_matrix",
    "cross_entropy_loss",
    "sur_loss",
    "multitask_class_survival_loss",
]

def cross_entropy_loss(*, logits, y, class_weight=None, focal_gamma: float | None = None):
    """Plain cross-entropy for training (paper-aligned). Optional focal modulation.
    Args:
        logits: (B, C)
        y: (B,)
        class_weight: optional Tensor(C,)
        focal_gamma: if provided (>0), apply (1 - p_y)^gamma to per-sample CE
    """
    assert logits.dim() == 2 and y.dim() == 1 and logits.size(0) == y.size(0)
    if focal_gamma is None or float(focal_gamma) <= 0.0:
        return F.cross_entropy(logits, y, weight=class_weight)
    logp = F.log_softmax(logits, dim=1)
    ce_per_sample = F.nll_loss(logp, y, weight=class_weight, reduction='none')
    with torch.no_grad():
        p = logp.exp()
        p_y = p.gather(1, y.unsqueeze(1)).squeeze(1)
    mod = (1.0 - p_y).pow(float(focal_gamma))
    return (mod * ce_per_sample).mean()



def _default_cost_matrix(K: int) -> torch.Tensor:
    """Return a default KxK cost matrix.
    Diagonal is 0; off-diagonals encode severity-aware costs for K=5.
    """
    if K == 5:
        return torch.tensor([
            [0, 7, 8, 9, 10],
            [200, 0, 7, 8, 9],
            [300, 200, 0, 7, 8],
            [400, 300, 200, 0, 7],
            [500, 400, 300, 200, 0],
        ], dtype=torch.float32)
    else:
        C = torch.ones(K, K, dtype=torch.float32)
        C.fill_diagonal_(0.0)
        return C



# SurvLoss (right-censored S-MAE) in PyTorch.
def sur_loss(
    pred: torch.Tensor,
    target,
) -> torch.Tensor:
    # unpack target
    assert isinstance(target, (tuple, list)) and len(target) == 2, \
        "sur_loss expects target as (t_obs, delta) for right-censoring."
    t_obs, delta = target

    # flatten to (B,)
    pred = pred.view(-1)
    t_obs = t_obs.view(-1).to(dtype=pred.dtype, device=pred.device)
    delta = delta.view(-1).to(device=pred.device)

    # masks
    m_event = (delta == 1)
    m_cens = (delta == 0)

    # 1) event errors: |y - ŷ|
    err_event = (t_obs[m_event] - pred[m_event]).abs()
    N_event = m_event.sum().to(dtype=pred.dtype)

    # 2) censored violating errors: only count when ŷ < c
    m_cens_viol = m_cens & (pred < t_obs)
    err_cens_viol = (t_obs[m_cens_viol] - pred[m_cens_viol]).abs()
    N_cens_viol = m_cens_viol.sum().to(dtype=pred.dtype)

    # means (may be NaN if the set is empty; no protective logic per project rule)
    mean_event = err_event.mean()
    mean_cens_viol = err_cens_viol.mean()

    # weighted average
    loss = (mean_event * N_event + mean_cens_viol * N_cens_viol) / (N_event + N_cens_viol)
    return loss


def multitask_class_survival_loss(
    *,
    logits_cls: torch.Tensor,
    y: torch.Tensor,
    # Optional class weights for CE（分类CE）
    ce_class_weight: torch.Tensor | None = None,
    # Survival part inputs（通过回调注入生存损失）
    sur_loss_fn=None,
    surv_pred: torch.Tensor | None = None,
    surv_target=None,
    # —— 基于同方差不确定性的自适应权重（Kendall & Gal, 2018）——
    # 若提供，则用:  (1/σ_cls^2) * L_ce + (1/σ_sur^2) * L_sur + log σ_cls + log σ_sur
    # 这里参数化为 log_sigma_*（标量 nn.Parameter），更稳定：σ = exp(log_sigma)
    log_sigma_cls: torch.Tensor | None = None,
    log_sigma_sur: torch.Tensor | None = None,
):
    """
    多任务联合损失（分类 + 生存分析），保持与项目既有训练主线一致：
      L = (1/σ_cls^2) * CE + (1/σ_sur^2) * SurLoss + log σ_cls + log σ_sur

    说明：
    - 分类项：**交叉熵**（可带类别权重），与论文主线训练保持一致；
    - 生存项：不在本文件实现具体生存算法，而是**通过回调 sur_loss_fn** 执行，避免引入新逻辑；
      * 推荐：将 (surv_pred, surv_target) 从外部数据管线/模型头传入；
      * 回退：若未提供 survival 张量，则调用 legacy 形式 `sur_loss_fn(logits_cls, y)`（与现有脚本兼容）。

    参数：
      logits_cls: (B, C) 分类logits
      y:         (B,)   分类标签
      ce_class_weight:  (C,) 或 None
      sur_loss_fn:  可调用对象；必须可被调用
      surv_pred / surv_target: 生存分支的预测与目标（若有）

    返回：
      loss: 标量张量
      logs: dict，含 {"L_ce", "L_sur"}
    """
    # 1) 分类交叉熵（与主线一致，避免新增训练范式）
    L_ce = cross_entropy_loss(logits=logits_cls, y=y, class_weight=ce_class_weight, focal_gamma=None)

    # 2) 生存损失（通过回调实现，不在此新增具体实现）
    if sur_loss_fn is None:
        raise RuntimeError(
            "multitask_class_survival_loss 需要提供 sur_loss_fn（生存损失实现）。"
        )

    if (surv_pred is not None) or (surv_target is not None):
        # 推荐路径：使用 (surv_pred, surv_target)
        L_sur = sur_loss_fn(surv_pred, surv_target)
    else:
        # 兼容路径：与现有脚本相同签名（例如 sur_loss(logits_cls, y)）
        L_sur = sur_loss_fn(logits_cls, y)

    # 3) 组合：仅保留不确定性加权（去掉固定权重回退）
    if (log_sigma_cls is None) or (log_sigma_sur is None):
        raise RuntimeError("multitask_class_survival_loss 现仅支持不确定性加权：请提供 log_sigma_cls 与 log_sigma_sur（nn.Parameter 标量）。")

    # σ = exp(log_sigma)； 1/σ^2 = exp(-2 * log_sigma)
    invvar_cls = torch.exp(-2.0 * log_sigma_cls)
    invvar_sur = torch.exp(-2.0 * log_sigma_sur)
    loss = invvar_cls * L_ce + invvar_sur * L_sur + (log_sigma_cls + log_sigma_sur)
    logs = {
        "L_ce": L_ce.detach(),
        "L_sur": L_sur.detach(),
        "invvar_cls": invvar_cls.detach(),
        "invvar_sur": invvar_sur.detach(),
        "log_sigma_cls": log_sigma_cls.detach(),
        "log_sigma_sur": log_sigma_sur.detach(),
        "mode": "uncertainty_weighted_only",
    }
    return loss, logs

def rank_loss(pred, t_obs, cens, margin=0.0):
    idx_event = (cens == 1).nonzero(as_tuple=True)[0]
    loss_terms = []
    for k in idx_event:
        mask_j = t_obs > t_obs[k]
        diff = pred[k] - pred[mask_j]
        loss_terms.append(torch.nn.functional.softplus(diff - margin))
    return torch.mean(torch.cat(loss_terms)) if loss_terms else pred.new_zeros(())


def ordinal_bce_loss(logits_ord, targets):
    """
    logits_ord: (B, 4)
    targets: (B,) ∈ {0,1,2,3,4}
    这是一个“不会放大学习信号”的非常温和的版。
    """
    device = logits_ord.device
    B = logits_ord.size(0)

    # 阈值编码：y_int < [1,2,3,4]，不再用 RUL 阈值
    thresholds = torch.tensor([1, 2, 3, 4], device=device).unsqueeze(0)  # (1,4)
    y_int = targets.long().unsqueeze(1)                                   # (B,1)
    y_ord = (y_int < thresholds).float()                                  # (B,4)

    # 轻微 smoothing，防止 logits 逼到 ±∞
    y_ord = y_ord * 0.9 + 0.05

    # 不做任何缩放、加权，只是普通 BCE 再 mean
    bce = F.binary_cross_entropy_with_logits(
        logits_ord, y_ord, reduction="none"
    )
    # sum over K, mean over B
    loss = bce.sum(dim=1).mean()
    return loss
import torch
from torch import Tensor


def discrete_survival_nll_pure(
        logits_h: torch.Tensor,  # (B, K)
        time_idx: torch.Tensor,  # (B,)
        delta: torch.Tensor,  # (B,)
        eps: float = 1e-7  # 【新增】必须支持这个参数
) -> torch.Tensor:
    """
    对齐“离散时间生存分析 + 右删失”的标准 NLL。
    增加了 eps 参数以防止 log(0) 导致的 NaN。
    """
    if logits_h.dim() != 2:
        raise ValueError(f"discrete_survival_nll_pure: logits_h must be (B,K), got {logits_h.shape}")

    B, K = logits_h.shape
    device = logits_h.device

    time_idx = time_idx.view(-1).long()
    delta = delta.view(-1).float()

    # 限制索引范围，防止越界
    time_idx = time_idx.clamp(min=0, max=K - 1)

    # 1) Hazard 计算与截断保护
    h = torch.sigmoid(logits_h)
    h = torch.clamp(h, min=eps, max=1.0 - eps)  # 核心保护

    # 2) log S_k = Σ_{j≤k} log(1-h_j)
    log_one_minus_h = torch.log(1.0 - h)
    log_S_all = torch.cumsum(log_one_minus_h, dim=1)

    idx = time_idx.unsqueeze(1)
    batch_idx = torch.arange(B, device=device).unsqueeze(1)

    # log S(Y_i)
    log_S_y = log_S_all[batch_idx, idx].squeeze(1)

    # log f(Y_i) = log h_y + Σ_{j<y} log(1-h_j)
    pad_zero = torch.zeros(B, 1, device=device)
    log_S_prev = torch.cat([pad_zero, log_S_all[:, :-1]], dim=1)
    log_S_prev_y = log_S_prev[batch_idx, idx].squeeze(1)

    log_h_y = torch.log(h[batch_idx, idx].squeeze(1))

    log_f_y = log_h_y + log_S_prev_y

    # 3) 组合似然
    log_likelihood = delta * log_f_y + (1.0 - delta) * log_S_y

    nll = -log_likelihood.mean()
    return nll


def calculate_expected_time(hazard_logits, bin_centers, T_max):
    """Bounded time from the grid origin. Keep the full survivor mass at T_max."""
    centers = torch.as_tensor(bin_centers,device=hazard_logits.device)
    if (hazard_logits.ndim != 2 or centers.shape != hazard_logits.shape[1:]
            or not centers.numel() or not torch.isfinite(centers).all()
            or not (0 < centers[0] and centers[-1] <= float(T_max) < float('inf'))
            or (centers[1:] < centers[:-1]).any()):
        raise ValueError("Expected one ordered midpoint per bin and a finite horizon")
    z = hazard_logits if hazard_logits.dtype == torch.float64 else hazard_logits.float()
    s = F.logsigmoid(-z).cumsum(1).exp()
    prev = torch.cat([torch.ones_like(s[:,:1]),s[:,:-1]],1)
    return ((prev-s)*centers).sum(1) + s[:,-1]*float(T_max)


def legacy_event_conditional_time(hazard_logits, bin_centers):
    """Archive only, for the original Table 8 and fixed-age V2 training code."""
    h = torch.sigmoid(hazard_logits).clamp(1e-7,1-1e-7)
    log_S = torch.cumsum(torch.log(1-h),dim=1)
    pad = torch.zeros(h.size(0),1,device=h.device)
    mass = (torch.log(h)+torch.cat([pad,log_S[:,:-1]],dim=1)).exp()
    mass = mass/(mass.sum(dim=1,keepdim=True)+1e-8)
    return (mass*bin_centers.unsqueeze(0)).sum(dim=1)
