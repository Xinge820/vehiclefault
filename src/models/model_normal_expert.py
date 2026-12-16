import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from typing import Dict, Optional, Tuple
from src.modules.rformerEncoder import RFormerEncoder
from src.modules.bge_m3Encoder_update import HybridBGEEncoder
#from src.modules.bge_m3Encoder import HybridBGEEncoder



class BackboneMLP(nn.Module):
    def __init__(self, d_in, d_hidden=256, d_out=256, n_layers=2, dropout=0.1):
        super().__init__()
        layers = []
        dims = [d_in] + [d_hidden] * (n_layers - 1) + [d_out]
        for i in range(len(dims) - 1):
            layers.extend([nn.Linear(dims[i], dims[i + 1]), nn.GELU(), nn.Dropout(dropout)] if i < len(dims) - 2 else [
                nn.Linear(dims[i], dims[i + 1])])
        self.net = nn.Sequential(*layers)
        self.out_dim = d_out

    def forward(self, x): return self.net(x)


class ScaniaFaultModel(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.cfg = cfg
        self.task = getattr(cfg, "task", "survival")

        # 1. RFormer
        self.rformer = RFormerEncoder(
            input_dim=cfg.input_channels, n_embd=cfg.d_model, n_head=cfg.nhead,
            n_layer=cfg.num_layers, win_len=cfg.patch_len
        )

        # 2. Semantic Router
        self.sem_encoder = HybridBGEEncoder(cfg.bge_cfg, d_numerical_in=cfg.d_model)
        self.num_experts = int(getattr(cfg, "num_experts", 3))

        d_sem = self.sem_encoder.d_llm
        d_num = cfg.d_model

        # 3. FiLM
        self.film = nn.Sequential(
            nn.LayerNorm(d_sem),
            nn.Linear(d_sem, 2 * d_num),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        # 4. Shared Backbone
        self.shared_backbone = BackboneMLP(
            d_in=d_num,
            d_hidden=cfg.moe_hidden,
            d_out=cfg.moe_out,
            n_layers=cfg.moe_layers,
            dropout=cfg.moe_dropout
        )

        # 5. Experts (Hard Routing)
        self.moe = nn.ModuleList(
            [nn.Linear(self.shared_backbone.out_dim, self.shared_backbone.out_dim) for _ in range(self.num_experts)]
        )

        # 6. Heads
        self.head_hazard = None
        self.head_rul = None

        if self.task in ["survival", "multitask"]:
            self.head_hazard = nn.Linear(self.shared_backbone.out_dim, cfg.num_surv_bins)

        if self.task in ["rul", "multitask"]:
            self.head_rul = nn.Linear(self.shared_backbone.out_dim, 1)

        self.w_surv = float(getattr(cfg, "loss_surv_weight", 1.0))
        self.w_rul = float(getattr(cfg, "loss_rul_weight", 1.0))

    def forward(self, X, padding_mask=None, raw_x=None, **kwargs):
        task = self.task

        # --- 1. RFormer ---
        tf_mask = (padding_mask == 0) if padding_mask is not None else None
        h_seq, alpha_seq = self.rformer(X, src_key_padding_mask=tf_mask)  # (B, N, D)

        # --- 2. Proxy Embedding ---
        if padding_mask is not None:
            mask_f = padding_mask.unsqueeze(-1).float()
            alpha_sample = (alpha_seq * mask_f).sum(1) / mask_f.sum(1).clamp(1.0)

            h_proxy = []
            for b in range(X.size(0)):
                valid_idx = torch.where(padding_mask[b] == 1)[0]
                if valid_idx.numel() == 0:
                    h_proxy.append(h_seq[b, -1, :])
                    continue
                w = alpha_seq[b, valid_idx, 0]
                w = F.softmax(w, dim=0)
                hb = h_seq[b, valid_idx, :]
                h_proxy.append((hb * w.unsqueeze(-1)).sum(0))
            h_proxy = torch.stack(h_proxy, dim=0)
        else:
            alpha_sample = alpha_seq.mean(1)
            h_proxy = h_seq[:, -6:, :].mean(1)

        # --- 3. Router ---
        enc_out = self.sem_encoder(h_proxy, raw_x=raw_x, alpha=alpha_sample)
        # enc_out["final_prob"]: (B, E)

        # --- 4. FiLM Modulation ---
        B, N, D = h_seq.shape
        z_sem = enc_out["z_sem"]

        gb = self.film(z_sem)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = torch.tanh(gamma)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)

        h_film = h_seq * (1.0 + gamma) + beta

        # --- 5. Hard MoE Execution (修正为硬路由) ---

        # A. Shared Backbone (所有样本都通过)
        x_shared = self.shared_backbone(h_film)  # (B, N, moe_out)

        # B. 确定每个样本选中的专家 (Top-1)
        p_final = enc_out["final_prob"]  # (B, E)
        expert_indices = torch.argmax(p_final, dim=1)  # (B,) -> 每个样本对应一个专家ID

        # C. 初始化输出容器
        # 形状保持 (B, N, moe_out)
        feats_seq = torch.zeros_like(x_shared)

        # D. 遍历专家，只处理被分配的样本
        for i, expert in enumerate(self.moe):
            # 找到 Batch 中分配给专家 i 的索引
            batch_idx = (expert_indices == i).nonzero(as_tuple=True)[0]

            if len(batch_idx) > 0:
                # 1. 选出数据: (Batch_Subset, N, moe_out)
                inp = x_shared[batch_idx]

                # 2. 专家前向传播
                out = expert(inp)

                # 3. 填回结果
                feats_seq[batch_idx] = out

        # --- 6. Final Pooling ---
        if padding_mask is not None:
            mask_f = padding_mask.unsqueeze(-1).float()
            feats = (feats_seq * mask_f).sum(1) / mask_f.sum(1).clamp(1.0)
        else:
            feats = feats_seq.mean(1)

        # --- 7. Heads ---
        out = {
            "alpha": alpha_sample,
            "top1": enc_out["top1"],
            "teacher_target": enc_out.get("teacher_target", None),
            "expert_indices": expert_indices  # 可选：返回选了哪个专家用于分析
        }

        if task in ["survival", "multitask"]:
            out["hazard_logits"] = self.head_hazard(feats)

        if task in ["rul", "multitask"]:
            out["rul"] = self.head_rul(feats).squeeze(-1)

        return out