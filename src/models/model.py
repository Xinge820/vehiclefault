import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from typing import Dict, Optional, Tuple
from src.modules.rformerEncoder import RFormerEncoder
from src.modules.bge_m3Encoder_update import HybridBGEEncoder
from src.modules.routerretriver import RouterRetriever, LoRAExperts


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
        self.rformer = RFormerEncoder(
            input_dim=cfg.input_channels, n_embd=cfg.d_model, n_head=cfg.nhead,
            n_layer=cfg.num_layers, win_len=cfg.patch_len
        )
        self.sem_encoder = HybridBGEEncoder(cfg.bge_cfg, d_numerical_in=cfg.d_model)
        self.num_experts = int(getattr(cfg, "num_experts", 3))

        #d_concat = cfg.d_model + self.sem_encoder.d_llm
        #self.shared_backbone = BackboneMLP(d_concat, cfg.moe_hidden, cfg.moe_out, cfg.moe_layers, cfg.moe_dropout)
        # 语义维度
        d_sem = self.sem_encoder.d_llm
        d_num = cfg.d_model

        #  FiLM: z_sem -> (gamma, beta) 维度对齐到数值通道 d_model
        self.film = nn.Sequential(
            nn.LayerNorm(d_sem),
            nn.Linear(d_sem, 2 * d_num),
        )

        # 关键：零初始化，让训练初期 h'≈h（不会一上来炸）
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        # MoE backbone 输入不再是 concat，而是数值维度 d_model
        self.shared_backbone = BackboneMLP(
            d_in=d_num,  # ← 从 d_concat 改成 d_model
            d_hidden=cfg.moe_hidden,
            d_out=cfg.moe_out,
            n_layers=cfg.moe_layers,
            dropout=cfg.moe_dropout
        )
        self.moe = LoRAExperts(self.shared_backbone, self.num_experts, r=cfg.lora_r, alpha=cfg.lora_alpha)


        #self.moe = LoRAExperts(self.shared_backbone, self.num_experts, r=cfg.lora_r, alpha=cfg.lora_alpha)
        # --------- 按照task来创建 ----------
        self.head_hazard = None
        self.head_rul = None

        if self.task in ["survival", "multitask"]:
            self.head_hazard = nn.Linear(self.shared_backbone.out_dim, cfg.num_surv_bins)

        if self.task in ["rul", "multitask"]:
            self.head_rul = nn.Linear(self.shared_backbone.out_dim, 1)

        # loss weights
        self.w_surv = float(getattr(cfg, "loss_surv_weight", 1.0))
        self.w_rul = float(getattr(cfg, "loss_rul_weight", 1.0))

    def forward(self, X, padding_mask=None, raw_x=None, **kwargs):
        task = self.task
        # 1. RFormer
        # Mask: input(1=Valid) -> PyTorch(True=Pad)
        tf_mask = (padding_mask == 0) if padding_mask is not None else None
        h_seq, alpha_seq = self.rformer(X, src_key_padding_mask=tf_mask)

        # 2. Pooling (Valid Only)
        if padding_mask is not None:
            mask_f = padding_mask.unsqueeze(-1).float()
            alpha_sample = (alpha_seq * mask_f).sum(1) / mask_f.sum(1).clamp(1.0)

            # Tail-K Pooling
            h_proxy = []
            for b in range(X.size(0)):
                valid_idx = torch.where(padding_mask[b] == 1)[0]
                if valid_idx.numel() == 0:
                    h_proxy.append(h_seq[b, -1, :])  # fallback
                    continue

                # alpha weights on valid tokens
                w = alpha_seq[b, valid_idx, 0]  # (T,)
                # 稳定一点：用 softmax 归一化（避免 sum=0 或尺度漂）
                w = F.softmax(w, dim=0)  # (T,)

                hb = h_seq[b, valid_idx, :]  # (T, D)
                h_proxy.append((hb * w.unsqueeze(-1)).sum(0))  # (D,)

            h_proxy = torch.stack(h_proxy, dim=0)  # (B, D)

        else:
            alpha_sample = alpha_seq.mean(1)
            h_proxy = h_seq[:, -6:, :].mean(1)

        # 3. BGE & Router
        enc_out = self.sem_encoder(h_proxy, raw_x=raw_x, alpha=alpha_sample)

        # 4. MoE
        #z_sem = enc_out["z_sem"].unsqueeze(1).expand(-1, X.size(1), -1)
        #h_enh = torch.cat([h_seq, z_sem], dim=-1)

        #p_final = enc_out["final_prob"]  # [B, E]
        #p_flat = p_final.unsqueeze(1).expand(-1, X.size(1), -1).reshape(-1, self.num_experts)

        #feats = self.moe.forward_routed(h_enh.reshape(-1, h_enh.size(2)), p_flat, mode="hard", mass=0.9).view(X.size(0),
                                                                                                              #X.size(1),
                                                                                                              #-1)
        B, N, D = h_seq.shape  # D == cfg.d_model
        z_sem = enc_out["z_sem"]  # (B, d_sem)

        # ✅ FiLM: (B, d_sem) -> (B, 2*d_model) -> gamma/beta: (B, d_model)
        gb = self.film(z_sem)  # (B, 2D)
        gamma, beta = gb.chunk(2, dim=-1)

        # （可选）限制幅度，避免极端放大；你也可以先不加
        gamma = torch.tanh(gamma)  # [-1, 1] 更稳

        #  broadcast 到时间维： (B,1,D)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)

        #  数值序列被语义“条件调制”
        h_film = h_seq * (1.0 + gamma) + beta  # (B,N,D)

        # （可选）如果有 padding，把 pad 位置清零，避免污染后续
        if padding_mask is not None:
            h_film = h_film * padding_mask.unsqueeze(-1).to(h_film.dtype)

        # ===== MoE 路由不变 =====
        p_final = enc_out["final_prob"]  # (B, E)
        p_flat = p_final.unsqueeze(1).expand(-1, N, -1).reshape(-1, self.num_experts)

        feats = self.moe.forward_routed(
            h_film.reshape(-1, D), p_flat, mode="hard", mass=0.9
        ).view(B, N, -1)

        # Final Pool
        if padding_mask is not None:
            mask_f = padding_mask.unsqueeze(-1).float()
            feats = (feats * mask_f).sum(1) / mask_f.sum(1).clamp(1.0)
        else:
            feats = feats.mean(1)

        out = {
            "alpha": alpha_sample,
            "top1": enc_out["top1"],  # 学生路由
            "teacher_target": enc_out.get("teacher_target", None),
        }

        if task in ["survival", "multitask"]:
            assert self.head_hazard is not None, "head_hazard is disabled but task requires survival"
            out["hazard_logits"] = self.head_hazard(feats)

        if task in ["rul", "multitask"]:
            assert self.head_rul is not None, "head_rul is disabled but task requires rul"
            out["rul"] = self.head_rul(feats).squeeze(-1)

        # 5. Loss Logic
        teacher_idx = enc_out.get("teacher_target")
        if self.training and teacher_idx is not None:
            # 找 Router 中心
            centers = self.sem_encoder.physical_router.mu.detach().squeeze(0)  # [E]
            target_alpha = F.embedding(teacher_idx, centers.unsqueeze(1))  # [B, 1]

            loss_alpha = F.mse_loss(alpha_sample, target_alpha)

            loss_feat = 1.0 - F.cosine_similarity(enc_out["z_reprog"], enc_out["pilot_emb"][teacher_idx]).mean()

            p_teach = F.one_hot(teacher_idx, self.num_experts).float() * 0.9 + 0.1 / self.num_experts
            loss_prob = -(p_teach * F.log_softmax(enc_out["router_logits"], -1)).sum(-1).mean()

            w_alpha = 20.0
            out["loss_route"] = 1.0 * loss_feat + 0.5 * loss_prob + w_alpha * loss_alpha
            out["loss_alpha"] = loss_alpha
        return out