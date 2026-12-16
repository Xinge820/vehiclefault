import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from types import SimpleNamespace
from typing import Dict, Optional

# 假设这些模块在您的 src.modules 路径下
from src.modules.rformerEncoder import RFormerEncoder


# [Ablation] 移除语义编码器和路由模块的引用
# from src.modules.bge_m3Encoder import HybridBGEEncoder
# from src.modules.routerretriver import RouterRetriever, LoRAExperts


# -----------------------------
# 1. 标准 MLP 骨干
# -----------------------------
class BackboneMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 256, d_out: int = 256, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        dims = [d_in] + [d_hidden] * (n_layers - 1) + [d_out]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
        self.out_dim = d_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------
# 2. Pure Numerical Baseline (RFormer + MLP)
# -----------------------------
class ScaniaFaultModel(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.cfg = cfg

        # ===== 1) 数值编码器 (RFormer/PatchTST) =====
        self.rformer: Optional[RFormerEncoder] = None
        self._rformer_hparams = dict(
            n_embd=getattr(cfg, "d_model", 256),
            n_head=getattr(cfg, "nhead", 4),
            n_layer=getattr(cfg, "num_layers", 2),
            win_len=getattr(cfg, "rformer_win_len", getattr(cfg, "patch_len", 16)),
        )
        self.patch_len = self._rformer_hparams["win_len"]
        self.num_channels = None  # Lazy init

        # ===== 3) 主干网络 (Backbone) =====
        # [关键修改] 输入维度只包含 RFormer 的数值特征维度
        # 不再加上 self.sem_encoder.d_llm
        d_input = self._rformer_hparams["n_embd"]

        self.backbone = BackboneMLP(
            d_in=d_input,
            d_hidden=cfg.moe_hidden,
            d_out=cfg.moe_out,
            n_layers=cfg.moe_layers,
            dropout=cfg.moe_dropout,
        )
        self.backbone_out_dim = self.backbone.out_dim

        # ===== 4) 任务头 (Heads) =====
        self.task = getattr(cfg, "task", "rul")
        self.num_classes = int(getattr(cfg, "num_classes", 5))
        self.num_surv_bins = int(getattr(cfg, "num_surv_bins", 32))
        self.use_rec_score = bool(getattr(cfg, "use_rec_score", True))

        head_in_dim = self.backbone_out_dim
        if self.use_rec_score:
            head_in_dim += 1

        self.head_hazard = nn.Linear(head_in_dim, self.num_surv_bins) if self.task == "survival" else None
        self.head_rul = nn.Linear(head_in_dim, 1)
        self.head_cls = nn.Linear(head_in_dim, self.num_classes) if self.task in ("class", "multitask") else None
        self.use_ordinal_head = bool(getattr(cfg, "use_ordinal_head", False))
        self.head_ord = nn.Linear(head_in_dim, 4) if self.use_ordinal_head else None

        # ===== 5) 重构解码器 (Decoder) =====
        d_model = self._rformer_hparams["n_embd"]

        self.decoder = nn.Sequential(
            nn.Linear(self.backbone_out_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.proj_moe2dec = nn.Identity()

        self.head_recon_proj = None
        self.recon_downsample_factor = int(getattr(cfg, "recon_downsample_factor", 2))
        self.recon_len = max(1, self.patch_len // self.recon_downsample_factor)

        self.target_downsampler = nn.AdaptiveAvgPool1d(output_size=self.recon_len)
        self.register_buffer("channel_weights", None)

    def _ensure_rformer(self, C: int, device: torch.device):
        if self.rformer is None:
            self.rformer = RFormerEncoder(
                input_dim=C,
                n_embd=self._rformer_hparams["n_embd"],
                n_head=self._rformer_hparams["n_head"],
                n_layer=self._rformer_hparams["n_layer"],
                win_len=self._rformer_hparams["win_len"],
            ).to(device)
            self.num_channels = C

        if self.head_recon_proj is None:
            d_model = self._rformer_hparams["n_embd"]
            output_dim = C * self.recon_len
            self.head_recon_proj = nn.Linear(d_model, output_dim).to(device)

            weights = torch.zeros(C, device=device)
            hist_start = 1
            hist_end = min(1 + 97, C)
            if hist_start < hist_end:
                weights[hist_start:hist_end] = 1.0
            if C >= 8:
                weights[C - 8:C] = 1.0
            self.channel_weights = weights.view(1, 1, C, 1)

    def _encode_sequence(self, X: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._ensure_rformer(X.shape[2], X.device)
        return self.rformer(X, src_key_padding_mask=mask)

    def forward(self, X: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None,
                mask_ratio: float = 0.0,
                raw_x: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:

        # 1. Masking Logic
        X_in = X
        B, N, C, P = X_in.shape
        device = X.device

        mask_random = None
        X_masked = X_in
        if mask_ratio > 0:
            rand = torch.rand(B, N, device=device)
            if padding_mask is not None:
                mask_random = (rand < mask_ratio) & (padding_mask == 1)
            else:
                mask_random = (rand < mask_ratio)
            X_masked = X_in.clone()
            X_masked.masked_fill_(mask_random.unsqueeze(-1).unsqueeze(-1), 0.0)

        # 2. RFormer Encoding
        # h_seq: [B, N, d_model]
        h_seq = self._encode_sequence(X_masked, mask=padding_mask)

        # 3. Backbone Forward (Pure Numerical)
        # 直接把 RFormer 的输出送入 MLP 骨干
        feats_seq = self.backbone(h_seq)  # [B, N, D_out]

        out = {}

        # 4. Reconstruction Task
        rec_score_val = None
        if mask_random is not None:
            feats_seq_proj = self.proj_moe2dec(feats_seq)
            rec_feat = self.decoder(feats_seq_proj)
            rec_pred = self.head_recon_proj(rec_feat).view(B, N, C, self.recon_len)

            out["recon_pred"] = rec_pred
            out["mask"] = mask_random

            X_clean = X_in.clone()
            is_pad = (X_clean == -99.0)
            X_clean[is_pad] = 0.0
            X_target_small = self.target_downsampler(X_clean.view(-1, 1, P)).view(B, N, C, self.recon_len)
            out["recon_target"] = X_target_small

            sq_err = (rec_pred - X_target_small) ** 2
            if self.channel_weights is not None:
                sq_err = sq_err * self.channel_weights

            is_pad_float = is_pad.float().view(-1, 1, P)
            is_pad_small = F.adaptive_max_pool1d(is_pad_float, self.recon_len).view(B, N, C, self.recon_len) > 0.5
            mask_rec = mask_random.view(B, N, 1, 1)
            valid = (~is_pad_small) & mask_rec

            if valid.any():
                out["loss_recon"] = sq_err[valid].mean() * 100.0
            else:
                out["loss_recon"] = torch.tensor(0.0, device=device)

            valid_float = valid.float()
            err_patch = (sq_err * valid_float).sum((2, 3)) / valid_float.sum((2, 3)).clamp(1.0)
            mask_rec_patch = mask_random.float()
            err_patch = err_patch * mask_rec_patch

            rec_score = err_patch.new_zeros(B)
            topk_ratio = getattr(self.cfg, "rec_topk_ratio", 0.2)
            for b in range(B):
                m = mask_rec_patch[b] > 0
                if m.any():
                    k = max(1, int(m.sum().item() * topk_ratio))
                    vals, _ = torch.topk(err_patch[b][m], k)
                    rec_score[b] = vals.mean()
            out["rec_score"] = rec_score
            rec_score_val = rec_score

        # 5. Main Task Heads
        if padding_mask is not None:
            mask_float = padding_mask.unsqueeze(-1).float()
            feats_pooled = (feats_seq * mask_float).sum(1) / mask_float.sum(1).clamp(1.0)
        else:
            feats_pooled = feats_seq.mean(1)

        feats_final = feats_pooled
        if self.use_rec_score:
            s_rec = torch.log1p(rec_score_val).unsqueeze(-1).detach() if rec_score_val is not None else torch.zeros(B,
                                                                                                                    1,
                                                                                                                    device=device)
            feats_final = torch.cat([feats_pooled, s_rec], dim=-1)

        if self.head_hazard is not None: out["hazard_logits"] = self.head_hazard(feats_final)
        if self.head_rul is not None: out["rul"] = self.head_rul(feats_final)
        if self.head_cls is not None: out["logits"] = self.head_cls(feats_final)
        if self.head_ord is not None: out["logits_ord"] = self.head_ord(feats_final)

        return out