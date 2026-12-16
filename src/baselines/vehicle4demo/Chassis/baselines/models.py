"""
baselines/models.py
===================
三个经典时序分类 baseline，接口统一：

    model(x)  →  logits (B, num_classes)

    x: (B, T, C)   B=batch, T=seq_len, C=n_features

模型列表
--------
  LSTM1D        — 双层 LSTM + 最后隐状态分类
  CNN1D         — 三阶 1D 卷积 + 全局平均池化
  VanillaTransformer — 标准 TransformerEncoder + 均值池化
"""

import math
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# LSTM
# ─────────────────────────────────────────────────────────────────────────────
class LSTM1D(nn.Module):
    """
    双层双向 LSTM。
    取最后时刻的前向 + 后向隐状态拼接后过分类头。
    """

    def __init__(self, in_channels: int, num_classes: int,
                 hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = in_channels,
            hidden_size = hidden,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        out, _ = self.lstm(x)          # (B, T, 2*hidden)
        feat   = out[:, -1, :]         # 取最后时刻
        return self.head(feat)


# ─────────────────────────────────────────────────────────────────────────────
# 1D-CNN
# ─────────────────────────────────────────────────────────────────────────────
class _ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel=7, pool=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """
    三阶 1D 卷积 → 全局平均池化 → 分类头。
    输入 x: (B, T, C)，内部先转为 (B, C, T) 再做 Conv1d。
    """

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = nn.Sequential(
            _ConvBlock(in_channels,  64, kernel=7, pool=2),
            _ConvBlock(64,          128, kernel=5, pool=2),
            _ConvBlock(128,         256, kernel=3, pool=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) → (B, C, T)
        x = x.permute(0, 2, 1)
        x = self.backbone(x)           # (B, 256, T')
        x = self.pool(x)               # (B, 256, 1)
        return self.head(x)


# ─────────────────────────────────────────────────────────────────────────────
# Vanilla Transformer
# ─────────────────────────────────────────────────────────────────────────────
class _SinusoidalPE(nn.Module):
    """固定正弦位置编码（不可训练）。"""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class VanillaTransformer(nn.Module):
    """
    标准 TransformerEncoder（PyTorch 原生实现）。
    输入投影 → 正弦 PE → TransformerEncoder → 均值池化 → 分类头。
    """

    def __init__(self, in_channels: int, num_classes: int,
                 d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pe          = _SinusoidalPE(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model      = d_model,
            nhead        = nhead,
            dim_feedforward = d_model * 4,
            dropout      = dropout,
            batch_first  = True,
            norm_first   = True,    # Pre-LN，训练更稳定
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        x = self.input_proj(x)         # (B, T, d_model)
        x = self.pe(x)
        x = self.encoder(x)            # (B, T, d_model)
        x = x.mean(dim=1)             # 均值池化
        return self.head(x)


# ─────────────────────────────────────────────────────────────────────────────
# PatchTST
# ─────────────────────────────────────────────────────────────────────────────
class PatchTST(nn.Module):
    """
    PatchTST（论文: "A Time Series is Worth 64 Words"）用于时序分类。

    核心思路
    --------
    1. Channel-Independent：每个传感器通道单独处理，共享 Transformer 权重。
    2. Patching：将长序列切成固定长度的 patch，减少 token 数量、增大感受野。
    3. Transformer Encoder：对 patch 序列建模长程依赖。
    4. 分类头：对所有通道的均值池化表示拼接后做分类。

    输入
    ----
    x : (B, T, C)   B=batch, T=seq_len, C=n_channels

    输出
    ----
    logits : (B, num_classes)
    """

    def __init__(
        self,
        in_channels : int,
        num_classes  : int,
        seq_len      : int   = 256,   # 与 TOTAL_INPUT_LEN=(MAX_PATCHES-1)*STRIDE+PATCH_LEN 一致
        patch_len    : int   = 16,
        stride       : int   = 8,
        d_model      : int   = 128,
        nhead        : int   = 4,
        num_layers   : int   = 3,
        dropout      : float = 0.1,
    ):
        super().__init__()
        self.patch_len   = patch_len
        self.stride      = stride
        self.in_channels = in_channels

        # 有效 patch 数量（不做 padding）
        self.num_patches = (seq_len - patch_len) // stride + 1

        # Patch 投影：每个 patch_len 维向量 → d_model
        self.patch_embed = nn.Linear(patch_len, d_model)

        # 可学习的位置编码（针对 patch 序列）
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer Encoder（通道间权重共享）
        enc_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = nhead,
            dim_feedforward = d_model * 4,
            dropout         = dropout,
            batch_first     = True,
            norm_first      = True,   # Pre-LN，训练更稳定
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # 分类头：拼接 C 个通道的均值池化表示
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * in_channels, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, C)
        返回: (B * C, num_patches, patch_len)
        """
        B, T, C = x.shape
        # (B, C, T) → unfold 在最后维度
        x = x.permute(0, 2, 1)                        # (B, C, T)
        x = x.unfold(-1, self.patch_len, self.stride) # (B, C, num_patches, patch_len)
        B, C, P, L = x.shape
        x = x.reshape(B * C, P, L)                    # (B*C, num_patches, patch_len)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # 1. Patchify → (B*C, num_patches, patch_len)
        patches = self._patchify(x)

        # 2. Patch 投影 + 位置编码
        tokens = self.patch_embed(patches) + self.pos_embed  # (B*C, P, d_model)

        # 3. Transformer Encoder
        tokens = self.encoder(tokens)                         # (B*C, P, d_model)

        # 4. 均值池化 & LayerNorm
        tokens = self.norm(tokens.mean(dim=1))                # (B*C, d_model)

        # 5. 还原通道维度并拼接
        tokens = tokens.reshape(B, C, -1)                     # (B, C, d_model)
        tokens = tokens.reshape(B, C * tokens.shape[-1])      # (B, C * d_model)

        # 6. 分类头
        return self.head(tokens)


# ─────────────────────────────────────────────────────────────────────────────
# 工厂函数
# ─────────────────────────────────────────────────────────────────────────────
class GRU1D(nn.Module):
    """双层双向 GRU, 取最后时刻拼接前后向隐状态后过分类头."""
    def __init__(self, in_channels: int, num_classes: int,
                 hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size = in_channels, hidden_size = hidden,
            num_layers = num_layers, batch_first = True,
            bidirectional = True,
            dropout = dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        feat   = out[:, -1, :]
        return self.head(feat)


def build_model(name: str, in_channels: int, num_classes: int, seq_len: int = 256) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        return LSTM1D(in_channels, num_classes)
    if name == "gru":
        return GRU1D(in_channels, num_classes)
    if name == "cnn":
        return CNN1D(in_channels, num_classes)
    if name in ("transformer", "tf"):
        return VanillaTransformer(in_channels, num_classes)
    if name in ("patchtst", "patch_tst"):
        return PatchTST(in_channels, num_classes, seq_len=seq_len)
    raise ValueError(f"Unknown model: {name}. Choose from lstm / gru / cnn / transformer / patchtst")
