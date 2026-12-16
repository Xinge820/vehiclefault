"""
bge_m3Encoder_battery.py
========================
Battery-domain drop-in replacement for HybridBGEEncoder.

Customizes three domain-specific components for NASA BatteryAgingARC-FY08Q4:
  1. concept_texts: Li-ion battery degradation semantics (9 texts, 3 per expert)
  2. pilot_texts:   Expert anchor descriptions (3 texts, one per expert)
  3. system_prompt_static: Battery health domain context
  4. _calc_stats_enriched: RUL-based teacher routing (training) +
                            impedance/discharge-time heuristic (inference)

Expert mapping (num_experts=3):
  Expert 0 — Healthy / Early life        (normalised RUL > 0.6)
  Expert 1 — Active degradation          (0.2 < normalised RUL <= 0.6)
  Expert 2 — Near End-of-Life            (normalised RUL <= 0.2)

Battery feature channel layout in patch tensor (INPUT_DIM=16, w_dim=0):
  0:  discharge_time      — strongest capacity proxy; decreases monotonically
  1:  voltage_min         — end-of-discharge floor voltage
  2:  voltage_mean        — average terminal voltage during discharge
  3:  voltage_std         — voltage variation (increases with degradation)
  4:  voltage_start       — open-circuit voltage proxy
  5:  voltage_end         — proximity to cutoff voltage
  6:  voltage_slope_early — early polarization rate (V/s)
  7:  current_mean        — mean discharge current (near constant 2A)
  8:  current_std         — current variation
  9:  temp_mean           — average operating temperature
  10: temp_max            — peak temperature (rises with degradation)
  11: temp_rise           — ΔT during discharge
  12: charge_integral     — actual discharged capacity (Ahr)
  13: energy_integral     — actual energy delivered (Wh)
  14: Re                  — electrolyte resistance; increases with aging
  15: Rct                 — charge-transfer resistance; increases with aging

All features are Z-score normalized within each battery
(per-battery mean and std from preprocess4battery.py).
Under healthy conditions all features ≈ 0; degradation shifts them.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.modules.bge_m3Encoder_update import HybridBGEEncoder


class BatteryHybridBGEEncoder(HybridBGEEncoder):
    """
    Drop-in replacement for HybridBGEEncoder on NASA battery data.
    Inherits the full architecture; overrides only domain-specific texts
    and the teacher routing heuristic.
    """

    # ── Concept texts (9 = 3 per expert × 3 experts) ─────────────────────────
    _BATTERY_CONCEPT_TEXTS: list[str] = [
        # ---- Expert-0: Healthy / Early life (C0-C2) -------------------------
        "Healthy battery in early life: discharge time and capacity are near rated values; "
        "terminal voltage curve shows smooth profile; electrolyte resistance Re and charge-"
        "transfer resistance Rct are low and stable; no measurable capacity fade.",

        "Normal battery operation: discharge duration consistent with rated capacity; "
        "voltage start and mean within expected range; impedance parameters (Re, Rct) "
        "near baseline; temperature rise moderate and charge integral close to 2 Ahr.",

        "Early-life Li-ion cell: minimal capacity degradation; voltage slope early in "
        "discharge is gentle; Re and Rct are at or below battery-average baseline; "
        "energy integral is high and consistent across successive cycles.",

        # ---- Expert-1: Active degradation (C3-C5) ---------------------------
        "Degrading battery in mid-life: gradual reduction in discharge time and charge "
        "integral; terminal voltage mean decreasing; electrolyte resistance Re showing "
        "monotonic increase; mild capacity fade within 10-25% of rated capacity.",

        "Battery in active degradation phase: discharge capacity declining progressively; "
        "Re and Rct rising above battery-average baseline; temperature rise slightly "
        "elevated; voltage end approaching cutoff more quickly per cycle.",

        "Mid-life capacity fade: discharge time trending downward over consecutive cycles; "
        "impedance Re and Rct trending upward; voltage mean decreasing and voltage std "
        "increasing; capacity still above end-of-life threshold but fading steadily.",

        # ---- Expert-2: Near End-of-Life (C6-C8) -----------------------------
        "Battery approaching end-of-life: discharge time significantly below battery mean; "
        "charge integral near 1.4 Ahr threshold; Re and Rct substantially elevated; "
        "rapid voltage drop during discharge; capacity fade exceeds 25%.",

        "Near end-of-life Li-ion cell: discharge duration severely reduced; impedance "
        "parameters Re and Rct well above baseline; voltage start reduced; temperature "
        "rise elevated due to increased internal resistance; capacity near EOL threshold.",

        "End-of-life degradation: severe capacity loss; charge integral below 1.5 Ahr; "
        "Re and Rct at peak values for this battery; discharge time at minimum; "
        "voltage curve degraded with steep early drop; battery nearing failure criteria.",
    ]

    # ── Pilot texts (one per expert) ─────────────────────────────────────────
    _BATTERY_PILOT_TEXTS: list[str] = [
        "Expert0 Healthy: battery in early life with near-rated capacity; "
        "discharge time, voltage, and impedance (Re, Rct) all within healthy baseline; "
        "no measurable degradation trend.",

        "Expert1 Degrading: battery in active capacity fade; discharge time and charge "
        "integral declining; Re and Rct rising above baseline; mid-life degradation "
        "stage with capacity loss between 10-25%.",

        "Expert2 NearEOL: battery near end-of-life threshold; discharge time severely "
        "reduced; Re and Rct substantially elevated; capacity approaching 1.4 Ahr "
        "limit; immediate attention or replacement warranted.",
    ]

    # ── System prompt ─────────────────────────────────────────────────────────
    _BATTERY_SYSTEM_PROMPT: str = (
        "Domain: NASA BatteryAgingARC-FY08Q4 Li-ion battery aging dataset. "
        "Batteries (B0005/B0006/B0007/B0018) cycled at room temperature through "
        "repeated charge-discharge until 30% capacity fade (EOL = 1.4 Ahr from 2 Ahr rated). "
        "Sensors: per-cycle discharge time, voltage statistics, current statistics, "
        "temperature statistics, charge/energy integrals, EIS impedance (Re, Rct). "
        "Task: Route each discharge-cycle window into a degradation stage to support "
        "remaining useful life (RUL) estimation. "
        "Routing stages: Healthy (early life) | Degrading (active fade) | Near-EOL (critical)."
    )

    # ── Feature channel indices (w_dim=0, no channels skipped) ───────────────
    _CH_DISCHARGE_TIME  = 0
    _CH_VOLTAGE_MIN     = 1
    _CH_VOLTAGE_MEAN    = 2
    _CH_VOLTAGE_STD     = 3
    _CH_CHARGE_INTEGRAL = 12
    _CH_ENERGY_INTEGRAL = 13
    _CH_RE              = 14
    _CH_RCT             = 15

    # RUL normalised thresholds for 3-stage discretisation
    _RUL_HEALTHY_THR    = 0.6   # rul_norm > 0.6 → Expert 0
    _RUL_DEGRADING_THR  = 0.2   # rul_norm > 0.2 → Expert 1, else Expert 2

    # Inference feature thresholds (Z-score normalised, per-battery)
    _DISCHARGE_LOW_THR  = -1.0  # discharge_time clearly below battery mean
    _DISCHARGE_MID_THR  = -0.3  # discharge_time slightly below battery mean
    _IMPEDANCE_HIGH_THR =  1.0  # Re or Rct clearly above battery mean
    _IMPEDANCE_MID_THR  =  0.3  # Re or Rct slightly above battery mean

    # ──────────────────────────────────────────────────────────────────────────

    def __init__(self, configs, d_numerical_in: int = 256) -> None:
        super().__init__(configs, d_numerical_in)

        # Override domain identity — no channels to skip (all 16 are sensor features)
        self.domain = "battery"
        self.w_dim  = 0

        # Override texts
        self.concept_texts        = self._BATTERY_CONCEPT_TEXTS
        self.pilot_texts          = self._BATTERY_PILOT_TEXTS
        self.system_prompt_static = self._BATTERY_SYSTEM_PROMPT

        assert len(self.pilot_texts) == self.num_experts, (
            f"[BatteryHybridBGEEncoder] len(pilot_texts)={len(self.pilot_texts)} "
            f"must equal num_experts={self.num_experts}. Set --num_experts 3."
        )

        # Re-initialise concept/pilot embeddings with battery texts
        self._init_concepts()

        print(
            "[BatteryHybridBGEEncoder] Battery-specific texts and teacher logic active. "
            f"num_experts={self.num_experts}, w_dim={self.w_dim}"
        )

    # ── Battery-specific teacher routing ─────────────────────────────────────
    @torch.no_grad()
    def _calc_stats_enriched(
        self,
        x_patches: torch.Tensor,
        y_rul=None,
        labels=None,          # normalised RUL float tensor during training; None at inference
    ) -> list[dict]:
        """
        Battery teacher: assigns each sample to one of three routing experts.

        Training (labels != None)
        -------------------------
        labels : FloatTensor (B,) of normalised RUL values in [0, 1]
          > 0.6  → Expert 0 (Healthy)
          > 0.2  → Expert 1 (Degrading)
          <= 0.2 → Expert 2 (Near-EOL)

        Inference (labels is None)
        --------------------------
        Heuristic based on mean discharge_time, Re, Rct across the window:
          discharge_time < -1.0 AND (Re > 1.0 OR Rct > 1.0) → Expert 2
          discharge_time < -0.3 OR Re > 0.3 OR Rct > 0.3    → Expert 1
          otherwise                                          → Expert 0
        """
        x = x_patches.detach()
        B, N, C, P = x.shape

        # ── Training: use normalised RUL directly ─────────────────────────────
        if labels is not None:
            stats_list: list[dict] = []
            for i in range(B):
                rul_norm = float(labels[i].item())
                if rul_norm > self._RUL_HEALTHY_THR:
                    teacher_id = 0
                elif rul_norm > self._RUL_DEGRADING_THR:
                    teacher_id = 1
                else:
                    teacher_id = 2
                stats_list.append({
                    "teacher_id":   teacher_id,
                    "wear_score":   float(1.0 - rul_norm),
                    "instab_score": float(max(0.0, self._RUL_DEGRADING_THR - rul_norm)),
                })
            return stats_list

        # ── Inference: feature-based heuristic ───────────────────────────────
        # Reshape to (B, N*P, C) for per-window statistics
        x_seq = x.permute(0, 1, 3, 2).reshape(B, N * P, C)   # (B, L, C)
        stats_list = []

        for i in range(B):
            seq = x_seq[i]           # (L, C)
            seq_mean = seq.mean(dim=0)   # (C,)

            discharge_time_mean = seq_mean[self._CH_DISCHARGE_TIME].item() \
                if C > self._CH_DISCHARGE_TIME else 0.0
            re_mean  = seq_mean[self._CH_RE].item()  if C > self._CH_RE  else 0.0
            rct_mean = seq_mean[self._CH_RCT].item() if C > self._CH_RCT else 0.0

            impedance_elevated = (re_mean > self._IMPEDANCE_HIGH_THR or
                                  rct_mean > self._IMPEDANCE_HIGH_THR)
            impedance_rising   = (re_mean > self._IMPEDANCE_MID_THR or
                                  rct_mean > self._IMPEDANCE_MID_THR)
            discharge_low      = discharge_time_mean < self._DISCHARGE_LOW_THR
            discharge_mid      = discharge_time_mean < self._DISCHARGE_MID_THR

            if discharge_low and impedance_elevated:
                teacher_id = 2   # Near-EOL
            elif discharge_mid or impedance_rising:
                teacher_id = 1   # Degrading
            else:
                teacher_id = 0   # Healthy

            wear_score    = max(0.0, -discharge_time_mean)
            instab_score  = max(re_mean, rct_mean)

            stats_list.append({
                "teacher_id":   int(teacher_id),
                "wear_score":   float(wear_score),
                "instab_score": float(instab_score),
            })

        return stats_list
