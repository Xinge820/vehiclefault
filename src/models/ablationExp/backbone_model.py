import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from src.modules.rformerEncoder import RFormerEncoder


class ScaniaFaultModel_NumOnly(nn.Module):
    """
    消融：只保留数值编码（RFormer）
    输入:
      X: (B, N, D_in)
      padding_mask: (B, N) 1=valid, 0=pad
    输出:
      out["rul"] (B,)  (task=rul/multitask)
      out["hazard_logits"] (B,K) (task=survival/multitask)
      out["alpha"] (B,1?) or (B,?) 取决于 rformer 的 alpha_seq 形状
    """
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.cfg = cfg
        self.task = getattr(cfg, "task", "rul")

        # 1) 数值编码器
        self.rformer = RFormerEncoder(
            input_dim=cfg.input_channels,
            n_embd=cfg.d_model,
            n_head=cfg.nhead,
            n_layer=cfg.num_layers,
            win_len=cfg.patch_len,
        )

        feat_dim = int(cfg.d_model)  # ✅ RFormer 输出维度

        # 2) Heads
        self.head_hazard = None
        self.head_rul = None

        if self.task in ["survival", "multitask"]:
            self.head_hazard = nn.Linear(feat_dim, cfg.num_surv_bins)

        if self.task in ["rul", "multitask"]:
            self.head_rul = nn.Linear(feat_dim, 1)

        self.tail_k = int(getattr(cfg, "tail_k", 6))

    def _masked_tailk_pool(self, h_seq: torch.Tensor, padding_mask: torch.Tensor):
        B, N, D = h_seq.shape
        k = min(self.tail_k, N)

        pooled = []
        for b in range(B):
            valid_idx = torch.where(padding_mask[b] == 1)[0]
            if valid_idx.numel() == 0:
                pooled.append(h_seq[b, -1, :])
            else:
                pooled.append(h_seq[b, valid_idx[-k:], :].mean(0))
        return torch.stack(pooled, dim=0)

    def forward(self, X, padding_mask=None, raw_x=None, **kwargs):
        tf_mask = (padding_mask == 0) if padding_mask is not None else None
        h_seq, alpha_seq = self.rformer(X, src_key_padding_mask=tf_mask)  # h_seq: (B,N,D)

        if padding_mask is not None:
            feats = self._masked_tailk_pool(h_seq, padding_mask)  # (B,D)
            mask_f = padding_mask.unsqueeze(-1).float()
            alpha_sample = (alpha_seq * mask_f).sum(1) / mask_f.sum(1).clamp(1.0)
        else:
            feats = h_seq[:, -min(self.tail_k, h_seq.size(1)):, :].mean(1)
            alpha_sample = alpha_seq.mean(1)

        out = {"alpha": alpha_sample}

        if self.task in ["survival", "multitask"]:
            out["hazard_logits"] = self.head_hazard(feats)

        if self.task in ["rul", "multitask"]:
            out["rul"] = self.head_rul(feats).squeeze(-1)

        return out
