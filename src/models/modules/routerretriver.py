import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAExperts(nn.Module):
    """
    LoRA Experts Adapter (MoE) - Hard routing only (Top-1)

    y = h + scaling * Delta_{argmax(probs)}(h)
    where Delta_e(h) = (h @ B_e) @ A_e
    """

    def __init__(self, backbone: nn.Module, num_experts: int, r: int = 4, alpha: float = 16.0):
        super().__init__()
        self.backbone = backbone
        self.num_experts = int(num_experts)
        self.r = int(r)
        self.alpha = float(alpha)

        # ---- infer D ----
        if hasattr(backbone, "out_dim"):
            D = int(backbone.out_dim)
        elif hasattr(backbone, "config") and hasattr(backbone.config, "hidden_size"):
            D = int(backbone.config.hidden_size)
        else:
            # fallback: find last Linear
            D = None
            for m in reversed(list(backbone.modules())):
                if isinstance(m, nn.Linear):
                    D = int(m.out_features)
                    break
            if D is None:
                raise ValueError(
                    "Could not infer output dim. Please set `backbone.out_dim` "
                    "or ensure the backbone contains an nn.Linear as the last projection."
                )

        self.D = D
        self.scaling = self.alpha / max(self.r, 1)

        # LoRA params: B [E, D, r], A [E, r, D]
        self.lora_b = nn.Parameter(torch.zeros(self.num_experts, D, self.r))
        self.lora_a = nn.Parameter(torch.empty(self.num_experts, self.r, D))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.lora_b)
        nn.init.kaiming_normal_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """No routing: pure backbone."""
        return self.backbone(x)

    @torch.no_grad()
    def _check_probs_shape(self, probs: torch.Tensor):
        if probs.dim() == 1:
            return
        if probs.dim() != 2:
            raise ValueError(f"probs must be [B,E] or [E], got shape {tuple(probs.shape)}")
        if probs.size(1) != self.num_experts:
            raise ValueError(f"probs E={probs.size(1)} != num_experts={self.num_experts}")

    def forward_routed(self, x: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        """
        只计算被选中的那个专家的矩阵乘法
        """
        # 1) Backbone
        h = self.backbone(x)  # [B, D]

        # 2) Normalize probs
        if probs.dim() == 1:
            probs = probs.unsqueeze(0)
        B, E = probs.shape

        # 3) Top-1 Selection
        idx = probs.argmax(dim=1)  # [B]

        # -------------------------------------------------
        # 4) Sparse Compute Optimization (Gather -> MatMul)
        # -------------------------------------------------

        # A. 选出对应的 LoRA 参数
        # lora_b: [E, D, r] -> selected_b: [B, D, r]
        selected_b = self.lora_b[idx]

        # lora_a: [E, r, D] -> selected_a: [B, r, D]
        selected_a = self.lora_a[idx]

        # B. 执行 Batch Matrix Multiplication (BMM)
        # h: [B, D] -> [B, 1, D] 用于 bmm
        h_uns = h.unsqueeze(1)

        # [B, 1, D] @ [B, D, r] -> [B, 1, r]
        delta_inner = torch.bmm(h_uns, selected_b)

        # [B, 1, r] @ [B, r, D] -> [B, 1, D]
        delta_out = torch.bmm(delta_inner, selected_a)

        # 移除中间的维度 [B, 1, D] -> [B, D]
        delta = delta_out.squeeze(1)

        # 5) Residual
        y = h + self.scaling * delta
        return y
