import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from types import SimpleNamespace
from typing import Dict, Optional

# 假设这些模块在您的 src.modules 路径下
from src.modules.rformerEncoder import RFormerEncoder
from src.modules.bge_m3Encoder import HybridBGEEncoder


# [Ablation] 移除 Router 和 LoRAExperts 的引用
# from src.modules.routerretriver import RouterRetriever, LoRAExperts


# -----------------------------
# 1. 标准 MLP 骨干 (用于替代 MoE)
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
# 2. Ablation Model (Only MLP, No MoE)
# -----------------------------
class ScaniaFaultModel(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.cfg = cfg

        # ===== 1) 数值编码器 (保持不变) =====
        self.rformer: Optional[RFormerEncoder] = None
        self._rformer_hparams = dict(
            n_embd=getattr(cfg, "d_model", 256),
            n_head=getattr(cfg, "nhead", 4),
            n_layer=getattr(cfg, "num_layers", 2),
            win_len=getattr(cfg, "rformer_win_len", getattr(cfg, "patch_len", 16)),
        )
        self.patch_len = self._rformer_hparams["win_len"]
        self.num_channels = None  # Lazy init

        # ===== 2) 语义编码器  =====
        self.sem_encoder = HybridBGEEncoder(cfg.bge_cfg, d_numerical_in=self._rformer_hparams["n_embd"])

        # ===== 3) 核心层：替换为纯 MLP =====
        # 移除 MoE, Router, Num_Experts 定义
        # 输入维度 = Patch特征 + 语义特征
        d_concat = self._rformer_hparams["n_embd"] + self.sem_encoder.d_llm

        # [Ablation] 直接实例化一个 MLP 作为主干网络，所有样本共享参数
        self.backbone = BackboneMLP(
            d_in=d_concat,
            d_hidden=cfg.moe_hidden,
            d_out=cfg.moe_out,
            n_layers=cfg.moe_layers,
            dropout=cfg.moe_dropout,
        )
        self.backbone_out_dim = self.backbone.out_dim

        # ===== 4) 任务头 (Heads) (保持不变) =====
        self.task = getattr(cfg, "task", "rul")
        self.num_classes = int(getattr(cfg, "num_classes", 5))
        self.num_surv_bins = int(getattr(cfg, "num_surv_bins", 32))
        self.use_rec_score = bool(getattr(cfg, "use_rec_score", True))

        # Head 输入维度
        head_in_dim = self.backbone_out_dim
        if self.use_rec_score:
            head_in_dim += 1

        self.head_hazard = nn.Linear(head_in_dim, self.num_surv_bins) if self.task == "survival" else None
        self.head_rul = nn.Linear(head_in_dim, 1)
        self.head_cls = nn.Linear(head_in_dim, self.num_classes) if self.task in ("class", "multitask") else None
        self.use_ordinal_head = bool(getattr(cfg, "use_ordinal_head", False))
        self.head_ord = nn.Linear(head_in_dim, 4) if self.use_ordinal_head else None

        # ===== 5) 重构解码器 (Decoder) (保持不变) =====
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
        h_seq = self._encode_sequence(X_masked, mask=padding_mask)

        # 3. Hybrid BGE Encoding (保留特征提取，但不做路由)
        if padding_mask is not None:
            mask_float = padding_mask.unsqueeze(-1).float()
            h_sum = (h_seq * mask_float).sum(dim=1)
            h_cnt = mask_float.sum(dim=1).clamp(min=1.0)
            h_proxy = h_sum / h_cnt
        else:
            h_proxy = h_seq.mean(dim=1)

        # 依然调用 Encoder 提取 z_sem (原始语义)
        # 这里的 z_reprog 理论上也可以用，但既然没有路由，只用 z_sem 也可以
        # 为了和 MoE 保持特征一致，建议只用 z_sem，或者 z_sem + z_reprog
        enc_out = self.sem_encoder(h_proxy, raw_x=raw_x)
        z_sem = enc_out["z_sem"]

        # 4. [Ablation] Feature Fusion & Single MLP Forward
        # 拼接 RFormer 特征 和 BGE 语义特征
        z_sem_expanded = z_sem.unsqueeze(1).expand(-1, N, -1)
        h_seq_enh = torch.cat([h_seq, z_sem_expanded], dim=-1)  # [B, N, D_concat]

        # [修改点] 直接通过唯一的 MLP 主干，不再分发
        feats_seq = self.backbone(h_seq_enh)  # [B, N, D_out]

        # 输出字典 (不再包含 router_logits, p_physical 等)
        # 训练脚本检查不到 'loss_route'，就会跳过 Teacher 监督
        out = {
            "z_sem": z_sem,
        }

        # 5. Reconstruction Task (保持不变，作为辅助)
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

        # 6. Main Task Heads (保持不变)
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

        # =========================================================================
        # 7. [Ablation] 移除 Route Consistency Loss
        # =========================================================================
        # 纯 MLP 模式下没有 "Teacher 指路" 的概念
        # 模型完全依靠 NLL Loss (预测准确度) 和 Recon Loss (重构质量) 进行端到端训练

        return out