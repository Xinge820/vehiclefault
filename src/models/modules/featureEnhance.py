import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEnhance(nn.Module):
    """
    [升级版 FiLM] 语义条件调制模块

    原理：
    直接接收 BGE 输出的连续语义向量 z_sem。
    通过 MLP 将语义向量投影为仿射参数 (Gamma, Beta)，对数值特征进行“软调节”。
    支持输入为 (B, D) 的聚合特征或 (B, T, D) 的序列特征（自动广播）。
    """

    def __init__(self, d_h: int, d_sem: int, hidden: int | None = None, dropout: float = 0.1):
        """
        Args:
            d_h: 数值特征维度 (RFormer dim)
            d_sem: 语义特征维度 (BGE dim, 例如 1024)
        """
        super().__init__()
        self.d_h = d_h
        self.d_sem = d_sem

        # 内部隐层维度
        self.hidden = hidden or max(d_h, 128)

        # 分组策略 (减少参数量，防止过拟合)
        # 优先尝试分为 8, 4, 2, 1 组
        self.num_groups = 1
        for g in [8, 4, 2, 1]:
            if d_h % g == 0:
                self.num_groups = g
                break
        self.group_size = d_h // self.num_groups

        # 缩放系数 (控制 FiLM 的初始影响力)
        self.scale_max = 0.3
        self.norm_h = nn.LayerNorm(d_h)

        # === 适配器 MLP ===
        # 输入是 d_sem (1024), 映射到 hidden
        self.adapter = nn.Sequential(
            nn.Linear(self.d_sem, self.hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU()
        )

        # 生成 Gamma 和 Beta (按组生成)
        self.to_dgamma = nn.Linear(self.hidden, self.num_groups)
        self.to_beta = nn.Linear(self.hidden, self.num_groups)

        # 初始化为 0，保证初始状态下 h_out ≈ h_in (Identity Mapping)
        nn.init.zeros_(self.to_dgamma.weight);
        nn.init.zeros_(self.to_dgamma.bias)
        nn.init.zeros_(self.to_beta.weight);
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, h_num: torch.Tensor, sem_info: dict):
        """
        Args:
            h_num: (B, d_h) 或 (B, T, d_h) 数值特征
            sem_info: 必须包含 'z_sem' (B, d_sem)
        """
        # 1. 获取连续语义向量
        z = sem_info.get("z_sem", None)

        # 容错：如果没有 z_sem，直接返回原特征
        if z is None:
            return h_num

        # 2. 语义投影 (B, d_sem) -> (B, hidden)
        hid = self.adapter(z)

        # 3. 预测调制参数 (B, Groups)
        dgamma = self.to_dgamma(hid)
        beta = self.to_beta(hid)

        # 4. 维度展开，匹配通道数
        dgamma = dgamma.repeat_interleave(self.group_size, dim=-1)
        beta = beta.repeat_interleave(self.group_size, dim=-1)

        # 5. 计算最终的 Gamma（有界）
        gamma = 1.0 + self.scale_max * torch.tanh(dgamma)

        # 6. 自动广播处理
        if h_num.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)

        # 7. 应用调制 (残差连接)
        return h_num + (gamma * self.norm_h(h_num) + beta)