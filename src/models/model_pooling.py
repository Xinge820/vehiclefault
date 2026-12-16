import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from typing import Dict, Optional, Tuple
from src.modules.rformerEncoder import RFormerEncoder
from src.modules.bge_m3Encoder_update import HybridBGEEncoder
#from src.modules.bge_m3Encoder_chassis import ChassisHybridBGEEncoder as HybridBGEEncoder
#from src.modules.bge_m3Encoder_aps import APSHybridBGEEncoder as HybridBGEEncoder
#from src.modules.bge_m3Encoder import HybridBGEEncoder
from src.modules.routerretriver import LoRAExperts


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

        # 1. RFormer Encoder
        self.rformer = RFormerEncoder(
            input_dim=cfg.input_channels, n_embd=cfg.d_model, n_head=cfg.nhead,
            n_layer=cfg.num_layers, win_len=cfg.patch_len
        )

        # 2. Semantic Router (BGE)
        # 允许通过 cfg.encoder_cls 注入不同域的编码器（如 BatteryHybridBGEEncoder）
        encoder_cls = getattr(cfg, "encoder_cls", None) or HybridBGEEncoder
        self.sem_encoder = encoder_cls(cfg.bge_cfg, d_numerical_in=cfg.d_model)
        self.num_experts = int(getattr(cfg, "num_experts", 3))

        # --- 【核心修改】简单高效的 Concat 融合层 ---
        d_sem = self.sem_encoder.d_llm  # BGE 输出维度 (e.g. 768 or 1024)
        d_model = cfg.d_model  # 时序特征维度 (e.g. 128)

        # 拼接后的维度是 d_model + d_sem
        # 我们必须通过 Linear 层将其降维回 d_model，否则后续 MoE 无法处理
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model + d_sem, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # 初始化投影层
        nn.init.xavier_uniform_(self.fusion_proj[0].weight)
        nn.init.zeros_(self.fusion_proj[0].bias)
        # ---------------------------------------------

        # 4. MoE Backbone & Experts
        # Shared Backbone (输入维度保持 d_model 不变)
        self.shared_backbone = BackboneMLP(
            d_in=d_model,
            d_hidden=cfg.moe_hidden,
            d_out=cfg.moe_out,
            n_layers=cfg.moe_layers,
            dropout=cfg.moe_dropout
        )
        # LoRA Experts (Wrapping the backbone)
        self.moe = LoRAExperts(self.shared_backbone, self.num_experts, r=cfg.lora_r, alpha=cfg.lora_alpha)

        # 5. Prediction Heads
        self.head_hazard = None
        self.head_rul = None

        if self.task in ["survival", "multitask"]:
            self.head_hazard = nn.Linear(self.shared_backbone.out_dim, cfg.num_surv_bins)

        if self.task in ["rul", "multitask"]:
            self.head_rul = nn.Linear(self.shared_backbone.out_dim, 1)

        self.head_cls = None
        if self.task == "classification":
            self.head_cls = nn.Linear(self.shared_backbone.out_dim, cfg.num_classes)

        # Loss weights
        self.w_surv = float(getattr(cfg, "loss_surv_weight", 1.0))
        self.w_rul = float(getattr(cfg, "loss_rul_weight", 1.0))

        # Top-K Ratio
        self.topk_ratio = 1.0

    def forward(self, X, padding_mask=None, raw_x=None, labels=None, **kwargs):
        task = self.task

        # --- 1. RFormer: 提取纯净时序特征 ---
        # h_seq: (B, N, d_model)
        tf_mask = (padding_mask == 0) if padding_mask is not None else None
        h_seq, alpha_seq = self.rformer(X, src_key_padding_mask=tf_mask)

        # --- 2. Proxy Calculation (用于 BGE 输入) ---
        if padding_mask is not None:
            # [重要] Detach alpha，防止 Router 的梯度回传破坏 RFormer 的注意力
            alpha_detached = alpha_seq.detach()

            mask_f = padding_mask.unsqueeze(-1).float()
            alpha_sample = (alpha_detached * mask_f).sum(1) / mask_f.sum(1).clamp(1.0)

            h_proxy = []
            for b in range(X.size(0)):
                valid_idx = torch.where(padding_mask[b] == 1)[0]
                if valid_idx.numel() == 0:
                    h_proxy.append(h_seq[b, -1, :])
                    continue
                w = alpha_detached[b, valid_idx, 0]
                w = F.softmax(w, dim=0)
                hb = h_seq[b, valid_idx, :]
                h_proxy.append((hb * w.unsqueeze(-1)).sum(0))
            h_proxy = torch.stack(h_proxy, dim=0)  # (B, D)
        else:
            assert padding_mask is not None

        # --- 3. Semantic Router (BGE) ---
        enc_out = self.sem_encoder(h_proxy, raw_x=raw_x, alpha=alpha_sample, labels=labels)
        z_sem = enc_out["z_sem"]  # (B, d_sem)
        p_final = enc_out["final_prob"]  # (B, num_experts)

        # --- 【核心修改】Concat 融合逻辑 ---
        B, N, D = h_seq.shape

        # 1. 广播语义向量: (B, d_sem) -> (B, 1, d_sem) -> (B, N, d_sem)
        z_sem_expanded = z_sem.unsqueeze(1).expand(-1, N, -1)

        # 2. 拼接: (B, N, d_model + d_sem)
        h_concat = torch.cat([h_seq, z_sem_expanded], dim=-1)

        # 3. 投影降维: (B, N, d_model + d_sem) -> (B, N, d_model)
        h_projected = self.fusion_proj(h_concat)

        # 4. 残差连接: 保留原始时序特征
        h_fused = h_seq + h_projected

        # 消除 padding 区域的噪声
        if padding_mask is not None:
            h_fused = h_fused * padding_mask.unsqueeze(-1).to(h_fused.dtype)

        # --- 5. Top-K Selection ---
        K = max(1, int(N * self.topk_ratio))

        # 依据 RFormer 的物理判断 (alpha_seq) 进行筛选
        patch_importance = alpha_seq.squeeze(-1)

        if padding_mask is not None:
            patch_importance = patch_importance.masked_fill(padding_mask == 0, float("-inf"))

        _, topk_idx = torch.topk(patch_importance, k=K, dim=1)

        # 从融合后的特征中提取
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, D)
        h_selected = torch.gather(h_fused, 1, gather_idx)  # (B, K, D)

        # --- 6. LoRA MoE Execution ---
        # 广播概率: (B, E) -> (B*K, E)
        p_flat = p_final.unsqueeze(1).expand(-1, K, -1).reshape(-1, self.num_experts)

        # 执行专家计算
        feats_selected = self.moe.forward_routed(
            h_selected.reshape(-1, D),
            p_flat,
        ).view(B, K, -1)

        #feats_selected = self.shared_backbone(h_selected.reshape(-1, D)).view(B, K, -1)

        # --- 7. Final Pooling (alpha-weighted) ---
        # 用 RFormer 的 patch 重要性权重做加权池化，比均值池化更准确
        topk_importance = torch.gather(patch_importance, 1, topk_idx)          # (B, K)
        topk_importance = topk_importance.masked_fill(topk_importance < -1e8, 0.0)
        topk_w = F.softmax(topk_importance, dim=1).unsqueeze(-1)                # (B, K, 1)
        feats  = (feats_selected * topk_w).sum(dim=1)                           # (B, moe_out)

        # --- 8. Heads ---
        out = {
            "alpha": alpha_sample,
            "top1": enc_out["top1"],
            "expert_probs": enc_out["final_prob"],
            "teacher_target": enc_out.get("teacher_target", None),
        }

        if task in ["survival", "multitask"]:
            out["hazard_logits"] = self.head_hazard(feats)

        if task in ["rul", "multitask"]:
            out["rul"] = self.head_rul(feats).squeeze(-1)

        if task == "classification":
            out["cls_logits"] = self.head_cls(feats)

        # --- 9. Loss Logic ---
        teacher_idx = enc_out.get("teacher_target")
        if self.training and teacher_idx is not None:
            centers = self.sem_encoder.physical_router.mu.detach().squeeze(0)
            target_alpha = F.embedding(teacher_idx, centers.unsqueeze(1))

            # Router Loss 1: Alpha 一致性
            loss_alpha = F.mse_loss(alpha_sample, target_alpha)

            # Router Loss 2: 语义特征对齐
            loss_feat = 1.0 - F.cosine_similarity(enc_out["z_reprog"], enc_out["pilot_emb"][teacher_idx]).mean()

            # Router Loss 3: 分类 CrossEntropy
            p_teach = F.one_hot(teacher_idx, self.num_experts).float() * 0.9 + 0.1 / self.num_experts
            loss_prob = -(p_teach * F.log_softmax(enc_out["router_logits"], -1)).sum(-1).mean()

            # routing loss 系数降低，防止路由辅助损失压制分类信号
            # loss_cls : loss_route 约为 1 : 0.5（原来约 1 : 2.5）
            out["loss_route"] = 0.2 * loss_feat + 0.2 * loss_prob + 0.1 * loss_alpha
            out["loss_alpha"] = loss_alpha

        return out