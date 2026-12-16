import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

PAD_VALUE = -99.0

class DiagnosticFusion(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(n_embd * 2, n_embd // 2),
            nn.Tanh(),
            nn.Linear(n_embd // 2, 1),
            nn.Sigmoid()
        )
        self.alpha_proj = nn.Sequential(
            nn.Linear(1, n_embd // 4),
            nn.GELU(),
            nn.Linear(n_embd // 4, n_embd),
            nn.Tanh()
        )
        nn.init.zeros_(self.alpha_proj[-2].weight)
        nn.init.zeros_(self.alpha_proj[-2].bias)
        nn.init.constant_(self.gate_net[2].bias, -2.0)

    def forward(self, h_dynamic, h_state):
        combined = torch.cat([h_dynamic, h_state], dim=-1)
        alpha = self.gate_net(combined) # [B, N, 1]
        h_base = h_dynamic + h_state
        gain = self.alpha_proj(alpha)
        h_final = h_base * (1.0 + gain)
        return h_final, alpha


class RFormerEncoder(nn.Module):
    def __init__(self, input_dim, n_embd, n_head, n_layer, win_len,
                 max_seq_len=1024, dropout=0.1, **kwargs):

        super().__init__()
        self.patch_dim = win_len * input_dim
        self.input_dim = input_dim  # 记录原始特征维度

        # ============================================================
        # 1. Dynamic Branch (保持不变)
        # ============================================================
        self.patch_proj = nn.Linear(self.patch_dim, n_embd)
        self.patch_norm = nn.LayerNorm(n_embd)
        self.pos_embedding = nn.Embedding(max_seq_len, n_embd)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_embd, nhead=n_head, dim_feedforward=n_embd * 4,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.dynamic_tf = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)

        # ============================================================
        # 2. State Branch
        # ============================================================

        self.state_encoder = nn.Sequential(
            nn.Linear(input_dim, n_embd),  # 接收所有通道的均值
            nn.GELU(),
            nn.Linear(n_embd, n_embd)  # 映射到融合空间
        )

        # ============================================================
        # 3. Fusion
        # ============================================================
        self.fusion_layer = DiagnosticFusion(n_embd)

        # Init
        nn.init.normal_(self.patch_proj.weight, std=0.02)
        nn.init.zeros_(self.patch_proj.bias)

        # 初始化 State Encoder
        for m in self.state_encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None):
        """
        x: (B, N, C, P) -> Batch, Num_Patches, Channels, Patch_Len
        """
        B, N, C, P = x.shape
        x_patches = x.permute(0, 1, 3, 2).contiguous()  # (B, N, P, C)

        # ============================================================
        # [Path A] State Branch (通用化改造)
        # ============================================================
        # 目标：计算 Patch 内所有特征的 Robust Mean

        # 1. 识别有效像素 (B, N, P, C)
        valid_pixel = (x_patches > -90.0).float()

        # 2. 结合 Token 级 Mask
        if src_key_padding_mask is not None:
            # Mask shape: (B, N) -> (B, N, 1, 1)
            token_valid = (~src_key_padding_mask).float().view(B, N, 1, 1)
            valid_pixel = valid_pixel * token_valid

        # 3. 计算加权均值
        # sum over P (dim=2) -> (B, N, C)
        num = (x_patches * valid_pixel).sum(dim=2)
        den = valid_pixel.sum(dim=2).clamp(min=1.0)  # 防止除零

        # x_state_raw: (B, N, C) 每个 Patch 每个通道的平均值
        x_state_raw = num / den

        # 4. 长度截断
        max_len = self.pos_embedding.num_embeddings
        if N > max_len:
            x_state_raw = x_state_raw[:, :max_len, :]

        # 5. 通过 MLP 提取状态特征

        h_state = self.state_encoder(x_state_raw)

        # ============================================================
        # [Path B] Dynamic Branch
        # ============================================================
        x_flat = x_patches.flatten(2)  # (B, N, P*C)

        # 进入 Linear 前，把 Padding 值强制变 0
        x_flat = torch.where(x_flat < -90.0, torch.zeros_like(x_flat), x_flat)

        h_dynamic = self.patch_proj(x_flat)
        h_dynamic = self.patch_norm(h_dynamic)

        # PosEmb & Truncate
        curr_N = h_dynamic.size(1)
        if curr_N > max_len:
            h_dynamic = h_dynamic[:, :max_len, :]
            curr_N = max_len
            if src_key_padding_mask is not None:
                src_key_padding_mask = src_key_padding_mask[:, :curr_N]
            h_state = h_state[:, :curr_N, :]  # 确保对齐

        pos_ids = torch.arange(curr_N, device=x.device).unsqueeze(0)
        h_dynamic = h_dynamic + self.pos_embedding(pos_ids)
        h_dynamic = self.dropout(h_dynamic)

        # Transformer
        h_dynamic = self.dynamic_tf(h_dynamic, src_key_padding_mask=src_key_padding_mask)

        # ============================================================
        # Fusion
        # ============================================================
        h_final, alpha = self.fusion_layer(h_dynamic, h_state)
        return h_final, alpha