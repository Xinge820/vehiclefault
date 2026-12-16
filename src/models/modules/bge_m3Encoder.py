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
        # Normal (关键词：steady / consistent / no alarm)
        "Normal: steady signals, consistent baseline, no alarms.",
        "Normal: smooth operation, stable readings, within limits.",
        "Normal: quiet behavior, low noise, no anomalies.",

        # Wear (关键词：drift / gradual / accumulation)
        "Wear: gradual drift, slow accumulation, progressive degradation.",
        "Wear: long-horizon upward drift, smooth change, aging effect.",
        "Wear: progressive wear-out, accumulating damage, trending deterioration.",

        # Instability (关键词：oscillation / switching / jitter)
        "Instability: oscillation, rapid switching, unstable regime.",
        "Instability: jittery behavior, bursty spikes, erratic fluctuations.",
        "Instability: intermittent surges, abrupt jumps, chaotic variation."
]
        self.pilot_texts = [
            "Expert0 Normal: steady baseline, stable readings, no anomalies.",
            "Expert1 Wear: gradual drift, accumulating wear, progressive degradation.",
            "Expert2 Instability: oscillation, rapid switching, erratic fluctuations."
        ]
        # 固定文本 prompt
        self.system_prompt_static = "Scania truck condition monitoring."


        self._init_concepts()

        # 459 索引（来自 configs）
        self.idx_459 = getattr(configs, "idx_459_in_hist", None)

        # 阈值
        self.teacher_thr = getattr(configs, "teacher_thr", None)

        # 把 HIST_COLS 注入进来，便于 name->idx
        self.hist_cols = getattr(configs, "hist_cols", None)

        # ========= 核心：动态 stats -> 1 个 prompt token（不走 tokenizer）=========
        # 输入 4 维：tail_std, h459_tail, v666_tail, tail_slope
        self.stats_proj = nn.Sequential(
            nn.Linear(4, self.d_llm),
            nn.Tanh()
        )
        self.stats_scale = nn.Parameter(torch.tensor(1.0))

        # 你也可以之后从训练集统计一下 mean/std 再替换这些
        self.register_buffer("stats_div", torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32))
        self._dbg_stats_buf = []
        self._dbg_every = int(getattr(configs, "dbg_every", 200))  # 每 200 step 打一次
        self._dbg_maxbuf = int(getattr(configs, "dbg_maxbuf", 4096))  # 缓冲上限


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

    def _calc_stats_enriched(self, x_patches):
        """
        Teacher rule (Relaxed Version):
        - Thresholds lowered from P95 to approx P75-P80 to capture early degradation.
        - Objective: Increase the population of Class 1 (Wear) and Class 2 (Instability)
          to prevent router collapse to Class 0.
        """
        x = x_patches.detach()
        B, N, C, P = x.shape
        x_seq = x.permute(0, 1, 3, 2).reshape(B, N * P, C)

        # ====== 0) thresholds (Relaxed Defaults) ======
        thr = getattr(self, "teacher_thr", None) or {}

        # --- Instability (Class 2) ---
        # 原值 0.05 (极高震荡)。
        # 新值 0.032: 只要有一定的“毛刺”或不稳定性就触发，不仅限于严重震荡。
        TAIL_STD_HI = float(thr.get("tail_std_hi", 0.042))
        H459_TAIL_HI = thr.get("h459_tail_hi", None)

        # --- Wear (Class 1) ---
        # 原值 1.80 (非常陡峭)。
        # 新值 1.25: 只要有明显的上升趋势（斜率 > 1.0 通常意味着正增长），就视为磨损。
        SLOPE_HI = float(thr.get("tail_slope_hi", 1.55))

        # 原值 1.65。
        # 新值 1.20: 放宽累积量的判定。
        V666_HI = float(thr.get("666_0_hi", 1.45))

        # 保持至少 1 票即可 (OR 逻辑)，保证最大召回率
        WEAR_MIN_VOTES = int(thr.get("wear_min_votes", 1))

        # 辅助特征的阈值 (如果使用了这些列，建议也给个默认宽松值)
        # 假设数据归一化后 mean=0, std=1，>1.5 属于显著偏离
        S3972_HI = thr.get("397_2_hi", 1.5)
        S3973_HI = thr.get("397_3_hi", 1.5)
        S3978_HI = thr.get("397_8_hi", 1.5)

        # 对于需要“变小”才算故障的指标，设置一个较低的负值
        V2914_LO = thr.get("291_4_low", -1.5)
        V2916_LO = thr.get("291_6_low", -1.5)

        # ====== 1) resolve feature indices ======
        hist_cols = getattr(self, "hist_cols", None) or getattr(self, "HIST_COLS", None)
        name2idx = {n: i for i, n in enumerate(hist_cols)} if isinstance(hist_cols, (list, tuple)) else {}

        def idx(name: str):
            j = name2idx.get(name, None)
            return j if (j is not None and 0 <= j < C) else None

        j_666 = idx("666_0")
        j_3972, j_3973, j_3978 = idx("397_2"), idx("397_3"), idx("397_8")
        j_2914, j_2916 = idx("291_4"), idx("291_6")

        # ====== 2) slicing logic (unchanged) ======
        C_CRIT = 16
        HIST_START, HIST_END = 2, 2 + 97
        FALLBACK_IDX_666 = 1

        out = []
        for i in range(B):
            # padding filter
            valid = x_seq[i][x_seq[i, :, 0] > -90.0]
            if valid.shape[0] < 6:
                out.append({"teacher_id": 0, "tail_std": 0.0, "h459_tail": 0.0, "v666_tail": 0.0, "tail_slope": 0.0})
                continue

            T = valid.shape[0]
            t0 = max(0, T - max(2, int(T * 0.3)))
            tail = slice(t0, None)

            cnt = valid[:, -C_CRIT:][:, :8]
            hist = valid[:, HIST_START:HIST_END]

            # ---- stats ----
            tail_std = hist[tail].std(dim=0).mean().item()
            tail_slope = (cnt[tail][-1] - cnt[tail][0]).max().item() if T > 1 else 0.0

            if j_666 is not None and j_666 < valid.shape[1]:
                v666_tail = valid[tail, j_666].mean().item()
            else:
                v666_tail = cnt[tail, FALLBACK_IDX_666].mean().item()

            h459_tail = 0.0
            if getattr(self, "idx_459", None) is not None and len(self.idx_459) > 0:
                rel = []
                for j in self.idx_459:
                    jj = int(j) - HIST_START
                    if 0 <= jj < (HIST_END - HIST_START):
                        rel.append(jj)
                if len(rel) > 0:
                    jj = torch.tensor(rel, device=hist.device, dtype=torch.long)
                    h459_tail = hist[tail][:, jj].mean().item()

            # ====== 3) votes (wear) ======
            wear_votes = 0
            if (tail_slope > SLOPE_HI): wear_votes += 1
            if (v666_tail > V666_HI):  wear_votes += 1

            if (S3972_HI is not None) and (j_3972 is not None):
                if valid[tail, j_3972].mean().item() > float(S3972_HI): wear_votes += 1
            if (S3973_HI is not None) and (j_3973 is not None):
                if valid[tail, j_3973].mean().item() > float(S3973_HI): wear_votes += 1
            if (S3978_HI is not None) and (j_3978 is not None):
                if valid[tail, j_3978].mean().item() > float(S3978_HI): wear_votes += 1

            if (V2914_LO is not None) and (j_2914 is not None):
                if valid[tail, j_2914].mean().item() < float(V2914_LO): wear_votes += 1
            if (V2916_LO is not None) and (j_2916 is not None):
                if valid[tail, j_2916].mean().item() < float(V2916_LO): wear_votes += 1

            # ====== 4) decision ======
            tid = 0
            is_instab = (tail_std > TAIL_STD_HI)
            if (H459_TAIL_HI is not None):
                is_instab = is_instab or (h459_tail > float(H459_TAIL_HI))

            if is_instab:
                tid = 2
            elif wear_votes >= WEAR_MIN_VOTES:
                tid = 1

            out.append({
                "teacher_id": int(tid),
                "tail_std": float(tail_std),
                "tail_slope": float(tail_slope),
                "v666_tail": float(v666_tail),
                "h459_tail": float(h459_tail),
                "wear_votes": int(wear_votes),
            })

        return out

    def forward(self, h_num, raw_x=None, alpha=None, labels=None):
        assert raw_x is not None, "HybridBGEEncoder.forward expects raw_x != None in your current setup."

        B = h_num.shape[0]
        device = h_num.device
        if h_num.dim() == 3:
            h_num = h_num.squeeze(1)

        # ===== 1) stats + teacher（只算一次）=====
        stats = self._calc_stats_enriched(raw_x)
        teacher_target = torch.tensor([s["teacher_id"] for s in stats], device=device, dtype=torch.long)

        # stats 向量 [B,4]
        stats_vec = torch.tensor(
            [[s.get("tail_std", 0.0), s.get("h459_tail", 0.0), s.get("v666_tail", 0.0), s.get("tail_slope", 0.0)]
             for s in stats],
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

        z_sem = F.normalize(
            self.backbone(inputs_embeds=inputs, attention_mask=mask).last_hidden_state[:, 0, :],
            dim=-1
        )

        return {
            "z_sem": z_sem,
            "z_reprog": z_reprog,
            "pilot_emb": self.pilot_emb,
            "teacher_target": teacher_target,
            "router_logits": logits_final,
            "final_prob": p_final,
            "top1": torch.argmax(p_final, dim=-1),
        }
