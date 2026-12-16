import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel, AutoTokenizer


class RBFRouter(nn.Module):
    def __init__(self, num_experts, gamma=10.0):
        super().__init__()
        self.num_experts = num_experts
        self.gamma = gamma
        init_mu = torch.linspace(0.1, 0.9, steps=num_experts).unsqueeze(0)
        self.mu = nn.Parameter(init_mu)

    def forward(self, alpha):
        diff = alpha - self.mu
        rbf_logits = -self.gamma * (diff ** 2)
        return rbf_logits


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_numerical, d_llm, n_heads=4, d_keys=None, attention_dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_llm // n_heads)
        self.n_heads = n_heads
        self.d_keys = d_keys
        self.scale = 1.0 / (d_keys ** 0.5)
        self.input_norm = nn.LayerNorm(d_numerical)
        self.query_projection = nn.Linear(d_numerical, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads
        D_k = self.d_keys

        target_normed = self.input_norm(target_embedding)
        q = self.query_projection(target_normed).view(B, L, H, D_k).transpose(1, 2).reshape(B * H, L, D_k)
        k = self.key_projection(source_embedding).view(S, H, D_k).transpose(0, 1).unsqueeze(0).expand(
            B, -1, -1, -1
        ).reshape(B * H, S, D_k)
        v = self.value_projection(value_embedding).view(S, H, D_k).transpose(0, 1).unsqueeze(0).expand(
            B, -1, -1, -1
        ).reshape(B * H, S, D_k)

        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        attn_weights = self.dropout(F.softmax(scores, dim=-1))
        out = torch.bmm(attn_weights, v).view(B, H, L, D_k).transpose(1, 2).contiguous().view(B, L, H * D_k)
        return self.out_projection(out), attn_weights


class HybridBGEEncoder(nn.Module):
    def __init__(self, configs, d_numerical_in=256):
        super().__init__()
        self.hf_name = getattr(configs, "model", "BAAI/bge-m3")
        print(f"[HybridBGE] Loading {self.hf_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_name, use_fast=True, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(self.hf_name, use_safetensors=False, local_files_only=True)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.d_llm = self.backbone.config.hidden_size
        self.router_scale = getattr(configs, "router_scale", 20.0)

        self.reprogrammer = ReprogrammingLayer(
            d_numerical_in, self.d_llm, n_heads=getattr(configs, "reprog_heads", 4)
        )
        self.reprog_scale = nn.Parameter(torch.tensor(1.0))

        self.num_experts = getattr(configs, "num_experts", 3)
        self.physical_router = RBFRouter(self.num_experts, gamma=10.0)
        self.phy_scale = nn.Parameter(torch.tensor(1.0))

        self.concept_texts = [
        # -------- Normal (C0-C2) --------
        "Normal route: variations follow climb/cruise/descend conditions; temperatures, pressures, and speeds change smoothly with altitude and throttle; no persistent drift across flights.",
        "Normal route: stable operation within the flight envelope; sensor baselines remain consistent between cycles even when Mach/altitude/TRA vary; low unexplained noise.",
        "Normal route: healthy engine response; fuel flow, corrected speeds, and pressure ratio behave consistently with operating conditions; stall margins do not show progressive loss.",

        # -------- Wear / Degradation (C3-C5) --------
        "Wear route: slow long-term degradation across cycles; persistent monotonic drift in condition indicators (e.g., temperatures/pressures/flows) beyond what flight conditions explain.",
        "Wear route: normal degradation stage; gradual accumulation and smooth trend over time; increasing mismatch between (flight conditions) and (engine sensor response) but still relatively stable.",
        "Wear route: progressive wear-out; drift becomes more noticeable with time, suggesting efficiency/flow degradation; changes are consistent and persistent rather than random spikes.",

        # -------- Instability / Abnormal phase (C6-C8) --------
        "Instability route: abnormal regime with high variability; fluctuations remain even after accounting for flight-phase changes; erratic behavior or bursts appear in sensor signals.",
        "Instability route: after a transition, deterioration accelerates; steeper changes over time and irregular patterns suggest onset of abnormal degradation rather than normal aging.",
        "Instability route: unstable dynamics; intermittent surges/jitter and reduced consistency across cycles; variability is not explained by altitude/Mach/TRA changes alone."
        ]

        # ========= 专家语义（3 类）=========
        self.pilot_texts = [
        # P0 Normal
        "Expert0 Normal: sensor behavior is consistent with flight-phase changes; stable baselines within operating envelope; no persistent drift or abnormal transition.",
        # P1 Wear / Degradation
        "Expert1 Wear: gradual long-horizon degradation across flights; monotonic or persistent drift in engine condition indicators; normal degradation stage that may later accelerate.",
        # P2 Instability / Abnormal phase
        "Expert2 Instability: abnormal phase or unstable regime; increased variability or erratic fluctuations beyond flight-condition effects; signs of accelerated deterioration after a transition."
        ]

        # ========= 固定 prompt（数据集背景知识） =========
        self.system_prompt_static = (
            "Domain: N-CMAPSS DS02 turbofan run-to-failure under real flight conditions (variable-length flight cycles). "
            "Task: Route each sample into a degradation stage using sensor trend magnitude and acceleration, "
            "after accounting for flight-condition changes (altitude, Mach, throttle, inlet temperature). "
            "Routing modes: Nominal Aging | Linear Degradation | Accelerated Failure."
        )

        self._init_concepts()


        # 阈值
        self.teacher_thr = getattr(configs, "teacher_thr", None)

        self.stats_proj = nn.Sequential(
            nn.Linear(2, self.d_llm),
            nn.Tanh()
        )
        self.stats_scale = nn.Parameter(torch.tensor(1.0))

        self.register_buffer(
            "stats_div",
            torch.ones(2, dtype=torch.float32)
        )

        # ==========打印teacher分布==================
        self.print_every = getattr(configs, "print_every", 200)  # 每 200 step 打一次
        self.register_buffer("step_counter", torch.zeros((), dtype=torch.long))
        self.register_buffer("teacher_router_cm", torch.zeros(self.num_experts, self.num_experts, dtype=torch.long))
        # =========================================

    def _init_concepts(self):
        device = next(self.backbone.parameters()).device
        with torch.no_grad():
            c_emb = self.backbone(
                **self.tokenizer(self.concept_texts, padding=True, truncation=True, return_tensors="pt").to(device)
            ).last_hidden_state[:, 0, :]
            self.register_buffer("concept_emb", c_emb)

            p_emb = self.backbone(
                **self.tokenizer(self.pilot_texts, padding=True, truncation=True, return_tensors="pt").to(device)
            ).last_hidden_state[:, 0, :]
            pilot_center = p_emb.mean(dim=0)
            self.register_buffer("pilot_center", pilot_center)
            self.register_buffer("pilot_emb", F.normalize(p_emb - pilot_center.unsqueeze(0), dim=-1))

            # 用 static prompt 做缓存（不要用模板）
            s_inputs = self.tokenizer(self.system_prompt_static, return_tensors="pt").to(device)
            self.register_buffer("static_prompt_emb", self.backbone.get_input_embeddings()(s_inputs["input_ids"]))
            self.register_buffer("static_prompt_mask", s_inputs["attention_mask"].long())

    @torch.no_grad()
    def _calc_stats_enriched(self, x_patches: torch.Tensor, y_rul: torch.Tensor = None, **kwargs):
        """
        统计视角的一组原始数据到专家的统计指标
        N-CMAPSS DS02 专用 Teacher
        物理依据：Dataset 文档 Figure 5 & 6。

        """
        x = x_patches.detach()
        B, N, C, P = x.shape

        # N-CMAPSS 前 4 个通道通常是工况 (W)，后面是传感器 (X_s)
        # 根据文档 Table 2，我们主要关注传感器变化 [cite: 90]
        w_dim = int(getattr(self, "w_dim", 4))

        # (B, L, C)
        x_seq = x.permute(0, 1, 3, 2).reshape(B, N * P, C)

        stats_list = []

        # -------------------------------------------------------------------------
        # 1. 定义 RUL 阶段 (根据 Table 5，EOL 约在 60-90 周期)
        # -------------------------------------------------------------------------
        # 我们把生命周期划分为三段：
        # Healthy: RUL > 40 (远离故障)
        # Transition: 15 < RUL <= 40 (中后期)
        # Critical: RUL <= 15 (濒死，斜率最大)

        for i in range(B):
            # 获取当前样本的 RUL (如果训练阶段有)
            current_rul = y_rul[i].item() if y_rul is not None else -1.0

            # 提取传感器数据
            # 注意：必须确保 x 已经做过标准化 (Z-score)，否则不同传感器量级不同无法比较斜率
            sensors = x_seq[i, :, w_dim:]  # (L, 14)

            if sensors.shape[0] < 10:
                stats_list.append({"teacher_id": 0, "wear_score": 0.0, "accel_score": 0.0})
                continue

            # ---------------------------------------------------------------------
            # 2. 计算物理特征：只看趋势 (Trend)
            # ---------------------------------------------------------------------
            # 文档指出退化是单调的 [cite: 405]。
            # 我们计算滑动窗口的斜率，取绝对值最大的那个传感器（因为不同故障影响不同传感器）

            # 方法：Linear Fit 或者简单的 (End - Start)
            # 为了鲁棒性，取尾部均值 - 头部均值
            L_len = sensors.shape[0]
            window = max(1, L_len // 5)

            start_val = sensors[:window].mean(dim=0)
            end_val = sensors[-window:].mean(dim=0)

            # diff: 每个传感器的总体变化量
            delta = (end_val - start_val).abs()

            # wear_score: 当前窗口内，变化最剧烈的那个传感器变了多少 (代表退化幅度)
            wear_score = delta.max().item()

            # accel_score: 二阶特征，用来区分 linear 和 steeper
            # (后半段斜率 - 前半段斜率) -> 只有在加速恶化时这个值才大
            mid = L_len // 2
            slope_1 = (sensors[mid].mean() - sensors[0].mean()).abs()
            slope_2 = (sensors[-1].mean() - sensors[mid].mean()).abs()
            accel_score = (slope_2 - slope_1).abs().item()  # 变化率的变化

            # ---------------------------------------------------------------------
            # 3. 教师决策逻辑 (Teacher Decision Logic)
            # ---------------------------------------------------------------------
            teacher_id = 0

            if y_rul is not None:
                # === 训练模式：RUL 为主，特征为辅 ===

                if current_rul > 40:
                    # RUL 很大 -> Expert 0 (Normal)
                    teacher_id = 0

                elif current_rul > 15:
                    # RUL 中等 -> Expert 1 (Transition)
                    # 此时 slope 应该开始变大
                    teacher_id = 1

                else:
                    # RUL 很小 -> Expert 2 (Critical/Failure)
                    # 文档说这是 "steeper abnormal degradation"
                    teacher_id = 2

            else:
                # === 推理模式：纯特征驱动 (Fallback) ===
                # 这里的阈值需要你根据 standardized data 调整
                # 假设 normalized data，变化超过 1.5 sigma 通常是显著异常

                if wear_score > 2.0:
                    teacher_id = 2  # 剧烈变化
                elif wear_score > 0.5:
                    teacher_id = 1  # 温和变化
                else:
                    teacher_id = 0  # 平稳

            stats_list.append({
                "teacher_id": int(teacher_id),
                "wear_score": float(wear_score),  # 代表退化幅度
                "instab_score": float(accel_score)  # 借用 instab 字段存加速度，方便不改接口
            })

        return stats_list

    def forward(self, h_num, raw_x=None, alpha=None, labels=None):
        assert raw_x is not None, "HybridBGEEncoder.forward expects raw_x != None in your current setup."

        B = h_num.shape[0]
        device = h_num.device
        if h_num.dim() == 3:
            h_num = h_num.squeeze(1)

        # ===== 1) stats + teacher（只算一次）=====
        stats = self._calc_stats_enriched(raw_x, labels=labels)
        teacher_target = torch.tensor([s["teacher_id"] for s in stats], device=device, dtype=torch.long)

        # stats 向量 [B,4]
        stats_vec = torch.tensor(
            [[s["wear_score"], s["instab_score"]] for s in stats],
            device=device, dtype=torch.float32
        )

        # 简单归一/截断（避免极端值让 tanh 饱和）
        stats_vec = stats_vec / (self.stats_div.to(device) + 1e-6)
        stats_vec = torch.clamp(stats_vec, -5.0, 5.0)

        # 动态 token: [B,1,d_llm]
        stats_token = (self.stats_proj(stats_vec) * self.stats_scale).unsqueeze(1)

        # ===== 2) 语义路 =====
        z_reprog, attn = self.reprogrammer(h_num.unsqueeze(1), self.concept_emb, self.concept_emb)
        z_reprog = F.normalize(z_reprog.squeeze(1) * self.reprog_scale - self.pilot_center, dim=-1)
        logits_sem = torch.matmul(z_reprog, self.pilot_emb.t()) * self.router_scale

        # ===== 3) 物理路 =====
        if alpha is None:
            alpha = torch.zeros(B, 1, device=device)
        logits_phy = self.physical_router(alpha)

        # ===== 4) 融合 =====
        #logits_final = logits_sem + (self.phy_scale * logits_phy)
        logits_final = logits_sem
        p_final = F.softmax(logits_final, dim=-1)

        # ===== 5) Prompt = static_prompt + stats_token + z_reprog_token =====
        prompt_emb = self.static_prompt_emb.expand(B, -1, -1)   # [B, Ls, d_llm]
        prompt_mask = self.static_prompt_mask.expand(B, -1)     # [B, Ls]

        inputs = torch.cat([prompt_emb, stats_token, z_reprog.unsqueeze(1)], dim=1)  # [B, Ls+2, d_llm]
        mask = torch.cat(
            [prompt_mask, torch.ones(B, 2, device=device, dtype=prompt_mask.dtype)],
            dim=1
        )

        out = self.backbone(inputs_embeds=inputs, attention_mask=mask)
        z_sem = F.normalize(out.last_hidden_state[:, 0, :], dim=-1)

        # ================================打印teacher分布==================================
        self.step_counter += 1

        t = teacher_target.detach()  # (B,)
        r = torch.argmax(p_final, dim=-1).detach()  # (B,)

        # 构造混淆矩阵 C_{k,j}
        K = self.num_experts
        cm = torch.zeros(K, K, device=t.device, dtype=torch.long)
        for k in range(K):
            mk = (t == k)
            if mk.any():
                cm[k] = torch.bincount(r[mk], minlength=K)

        # 累计
        # self.teacher_router_cm += cm.cpu()
        self.teacher_router_cm += cm.detach().to(self.teacher_router_cm.device)

        # 周期打印：行归一化 P(expert=j | teacher=k)
        if self.print_every > 0 and (int(self.step_counter.item()) % self.print_every == 0):
            cm_print = self.teacher_router_cm.float()
            row_sum = cm_print.sum(dim=1, keepdim=True) + 1e-6
            prob = (cm_print / row_sum)

            print(f"\n[Teacher->Router CM step={int(self.step_counter.item())}]")
            print("Counts (rows=teacher 0/1/2, cols=expert 0/1/2):")
            print(self.teacher_router_cm.tolist())
            print("P(expert | teacher) row-normalized:")
            print([[round(x, 3) for x in row] for row in prob.tolist()])

        # ===========================================================================================

        return {
            "z_sem": z_sem,
            "z_reprog": z_reprog,
            "pilot_emb": self.pilot_emb,
            "teacher_target": teacher_target,
            "router_logits": logits_final,
            "final_prob": p_final,
            "top1": torch.argmax(p_final, dim=-1),
        }
