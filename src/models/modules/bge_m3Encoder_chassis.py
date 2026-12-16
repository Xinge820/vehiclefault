"""
bge_m3Encoder_chassis.py
========================
Chassis-domain drop-in replacement for HybridBGEEncoder.

Fixes three root causes of low F1 on 5-class chassis fault classification:
  1. concept_texts / pilot_texts were N-CMAPSS turbofan-specific → replaced with
     chassis fault-specific semantic descriptions.
  2. system_prompt_static described turbofan flight cycles → replaced with
     chassis sensor context.
  3. Teacher routing logic used RUL-based thresholds (CMAPSS) → replaced with
     per-channel variance anomaly detection on chassis sensors.

Expert routing (5 experts matching num_experts=5):
    Expert 0 — Normal chassis operation
    Expert 1 — Steering fault
    Expert 2 — Suspension fault
    Expert 3 — Bearing fault
    Expert 4 — Brake fault (actuation)

Chassis sensor channel layout in feature tensor (INPUT_DIM=12):
    index  0 : time_s          (log1p scaled)     — condition
    index  1 : Δt              (log1p scaled)     — condition
    index  2 : speed_m_s
    index  3 : steering_angle_deg                 ← steering fault
    index  4 : yaw_rate_deg_s                     ← steering fault
    index  5 : acc_x_m_s2
    index  6 : acc_y_m_s2                         ← lateral / structural
    index  7 : acc_z_m_s2                         ← vertical / suspension
    index  8 : brake_pressure                     ← brake fault
    index  9 : bearing_vibration                  ← bearing fault
    index 10 : deflection_front_mm                ← suspension fault
    index 11 : deflection_rear_mm                 ← suspension fault

After w_dim=2 skip (drop time_s and Δt), sensor indices become 0-9
mapping to the channels above starting from speed_m_s.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.modules.bge_m3Encoder_update import HybridBGEEncoder


class ChassisHybridBGEEncoder(HybridBGEEncoder):
    """
    Drop-in replacement for HybridBGEEncoder on chassis fault data.
    Inherits the full architecture; only overrides domain-specific texts and
    the teacher routing heuristic.
    """

    # ── Concept texts (15 = 3 per expert × 5 experts) ───────────────────────
    _CHASSIS_CONCEPT_TEXTS: list[str] = [
        # ---- Expert-0: Normal operation (C0-C2) ----------------------------
        "Normal chassis: speed, steering angle, and yaw rate follow expected dynamics; "
        "lateral and vertical accelerations within bounds; suspension deflection symmetric "
        "and stable throughout the drive sequence.",

        "Normal vehicle operation: brake pressure responds consistently to driver input; "
        "bearing vibration low and correlated with speed; no persistent anomaly in any "
        "chassis sensor across the sequence.",

        "Healthy chassis dynamics: all sensor channels maintain stable baseline; no drift "
        "in suspension deflection, bearing vibration, or brake pressure; sensor inter-channel "
        "relationships preserved within normal operating envelope.",

        # ---- Expert-1: Steering fault (C3-C5) ------------------------------
        "Steering fault: abnormal deviation between commanded steering angle and measured "
        "yaw rate response; lateral acceleration mismatch or persistent offset suggests "
        "steering geometry failure or rack-and-pinion damage.",

        "Steering geometry anomaly: yaw rate does not track steering angle input as expected; "
        "lateral acceleration inconsistent with vehicle speed and turn radius; "
        "persistent angular error across the drive sequence.",

        "Steering system failure: abnormal steering angle variance with suppressed or delayed "
        "yaw rate response; kinematic coupling between steering and vehicle heading broken; "
        "rack-and-pinion or tie-rod fault signature.",

        # ---- Expert-2: Suspension fault (C3-C5) ----------------------------
        "Suspension fault: asymmetric or excessive suspension deflection on front or rear "
        "axle; elevated vertical acceleration variance; damping loss visible as prolonged "
        "oscillation in deflection channels after road excitation.",

        "Suspension damping loss: front or rear deflection channel shows persistent oscillation "
        "after bumps; vertical acceleration variance elevated; asymmetric deflection between "
        "front and rear axle indicates partial damper failure.",

        "Suspension structural anomaly: abnormal suspension deflection amplitude inconsistent "
        "with road speed; vertical acceleration spikes persist beyond normal settling time; "
        "spring or damper degradation signature in deflection sensors.",

        # ---- Expert-3: Bearing fault (C6-C8) -------------------------------
        "Bearing fault: elevated high-frequency vibration in bearing channel inconsistent "
        "with vehicle speed; persistent or growing vibration amplitude suggests bearing "
        "wear, spalling, or race damage.",

        "Bearing vibration anomaly: bearing vibration channel variance significantly elevated "
        "relative to vehicle speed; vibration amplitude grows over time; characteristic "
        "impulsive patterns consistent with rolling element or race defect.",

        "Bearing degradation: persistent high vibration amplitude in bearing sensor not "
        "explained by road input; vibration-speed correlation broken; fault signature "
        "consistent with spalling, wear, or lubrication failure in wheel bearing.",

        # ---- Expert-4: Brake fault (C9-C11) --------------------------------
        "Brake fault: irregular brake pressure modulation during braking events; "
        "longitudinal deceleration profile inconsistent with applied pressure level; "
        "pressure spikes, drops, or slow build-up indicate hydraulic or actuator fault.",

        "Brake system anomaly: variance in brake pressure channel significantly elevated; "
        "expected correlation between vehicle deceleration and brake pressure breaks down; "
        "actuation response is delayed, erratic, or asymmetric across events.",

        "Brake hydraulic fault: persistent brake pressure deviation from expected operating "
        "range; speed-to-brake-pressure coupling abnormal; fault signature consistent with "
        "seal degradation, valve failure, or air ingestion in hydraulic circuit.",
    ]

    # ── Pilot texts (one per expert, must match num_experts=5) ──────────────
    _CHASSIS_PILOT_TEXTS: list[str] = [
        "Expert0 Normal: all chassis subsystems healthy; sensor dynamics consistent with "
        "vehicle motion and road conditions; no fault signature detected in any subsystem.",

        "Expert1 Steering: abnormal steering response detected; yaw rate deviates from "
        "steering angle command; lateral acceleration mismatch; steering geometry or "
        "rack-and-pinion fault.",

        "Expert2 Suspension: abnormal suspension deflection detected; asymmetric or "
        "oscillatory deflection on front or rear axle; vertical acceleration elevated; "
        "damper or spring fault.",

        "Expert3 Bearing: elevated bearing vibration detected; vibration amplitude "
        "inconsistent with vehicle speed; growing or impulsive vibration pattern; "
        "rolling element or race fault.",

        "Expert4 Brake: brake system fault detected; irregular brake pressure dynamics; "
        "inconsistent deceleration response; hydraulic or actuator anomaly requiring "
        "inspection.",
    ]

    # ── System prompt ────────────────────────────────────────────────────────
    _CHASSIS_SYSTEM_PROMPT: str = (
        "Domain: Vehicle chassis fault diagnosis from onboard sensor timeseries. "
        "Sensors: vehicle speed, steering angle, yaw rate, longitudinal/lateral/vertical "
        "acceleration, brake pressure, bearing vibration, front/rear suspension deflection. "
        "Task: Route each drive sequence into a fault category based on sensor deviation "
        "patterns relative to normal vehicle dynamics. "
        "Fault categories: Normal | Structural Fault (steering/suspension/bearing) | "
        "Actuation Fault (brake)."
    )

    # ── Sensor channel indices AFTER w_dim=2 skip (0-based) ─────────────────
    _CH_SPEED           = 0
    _CH_STEERING        = 1
    _CH_YAW             = 2
    _CH_ACC_X           = 3
    _CH_ACC_Y           = 4
    _CH_ACC_Z           = 5
    _CH_BRAKE           = 6
    _CH_BEARING         = 7
    _CH_DEFLECT_FRONT   = 8
    _CH_DEFLECT_REAR    = 9

    # Variance threshold above which a channel is considered anomalous
    # (data is Z-score normalized → std≈1 under healthy conditions,
    #  variance≈1; persistent fault raises variance noticeably above 1.5)
    _ANOMALY_VARIANCE_THR = 1.5

    # ────────────────────────────────────────────────────────────────────────

    def __init__(self, configs, d_numerical_in: int = 256) -> None:
        # 1. Call parent __init__ (loads BGE backbone, sets CMAPSS texts, fits
        #    concept embeddings under CMAPSS texts — we will overwrite below)
        super().__init__(configs, d_numerical_in)

        # 2. Override domain identity & channel-skip config
        self.domain = "chassis"
        self.w_dim  = 2          # skip only time_s (0) and Δt (1)

        # 3. Override texts
        self.concept_texts        = self._CHASSIS_CONCEPT_TEXTS
        self.pilot_texts          = self._CHASSIS_PILOT_TEXTS
        self.system_prompt_static = self._CHASSIS_SYSTEM_PROMPT

        assert len(self.pilot_texts) == self.num_experts, (
            f"[ChassisHybridBGEEncoder] len(pilot_texts)={len(self.pilot_texts)} "
            f"must equal num_experts={self.num_experts}. "
            f"Either set num_experts=3 or adjust _CHASSIS_PILOT_TEXTS."
        )

        # 4. Re-initialise concept/pilot embeddings with chassis texts
        #    (overwrites the registered buffers set during super().__init__)
        self._init_concepts()

        print(
            "[ChassisHybridBGEEncoder] Chassis-specific texts and teacher logic active. "
            f"num_experts={self.num_experts}, w_dim={self.w_dim}, "
            f"anomaly_thr={self._ANOMALY_VARIANCE_THR}"
        )

    # ── Chassis-specific teacher routing ────────────────────────────────────
    @torch.no_grad()
    def _calc_stats_enriched(
        self,
        x_patches: torch.Tensor,
        y_rul=None,                 # unused for chassis; kept for API compatibility
        labels=None,                # GT class labels (0-4); used during training
    ) -> list[dict]:
        """
        Chassis teacher: assigns each sample in the batch to one of three
        routing experts (0=Normal, 1=Structural, 2=Actuation) based on
        per-channel variance of Z-score-normalized sensor data.

        Parameters
        ----------
        x_patches : Tensor, shape (B, N, C, P)
            Patch-format feature tensor as produced by ChassisPreprocessor.
        y_rul : ignored (no RUL concept in chassis task)

        Returns
        -------
        List of dicts with keys:
            teacher_id  : int   — routing expert index
            wear_score  : float — max structural channel variance
            instab_score: float — brake channel variance
        """
        x = x_patches.detach()
        B, N, C, P = x.shape

        # ── Training mode: use GT labels directly ─────────────────────────
        # Label-to-expert mapping mirrors LABEL_TO_INT in preprocess_chassis:
        #   0=normal → Expert 0
        #   1=steering_fault → Expert 1
        #   2=suspension_fault → Expert 2
        #   3=bearing_fault → Expert 3
        #   4=brake_fault → Expert 4
        if labels is not None:
            stats_list: list[dict] = []
            for i in range(B):
                lbl = int(labels[i].item())
                stats_list.append({
                    "teacher_id":   lbl,
                    "wear_score":   float(lbl > 0),
                    "instab_score": float(lbl == 4),
                })
            return stats_list

        # ── Inference mode: 5-class variance heuristic ───────────────────
        x_seq = x.permute(0, 1, 3, 2).reshape(B, N * P, C)
        stats_list = []

        for i in range(B):
            seq = x_seq[i]                          # (L, C)

            # Exclude padding tokens (pad_value = -99)
            valid_mask = (seq > -90.0).all(dim=-1)  # (L,)
            valid_seq  = seq[valid_mask]             # (V, C)

            if valid_seq.shape[0] < 5:
                stats_list.append({
                    "teacher_id":   0,
                    "wear_score":   0.0,
                    "instab_score": 0.0,
                })
                continue

            # Drop leading condition channels (time_s, Δt)
            sensors = valid_seq[:, self.w_dim:]     # (V, C-2)
            n_ch    = sensors.shape[1]

            var_per_ch = sensors.var(dim=0)         # (C-2,)

            # ── Per-fault variance scores ─────────────────────────────────
            bearing_var    = var_per_ch[self._CH_BEARING].item()       if n_ch > self._CH_BEARING       else 0.0
            brake_var      = var_per_ch[self._CH_BRAKE].item()         if n_ch > self._CH_BRAKE         else 0.0
            steering_var   = max(
                var_per_ch[self._CH_STEERING].item()                   if n_ch > self._CH_STEERING      else 0.0,
                var_per_ch[self._CH_YAW].item()                        if n_ch > self._CH_YAW           else 0.0,
            )
            suspension_var = max(
                var_per_ch[self._CH_ACC_Z].item()                      if n_ch > self._CH_ACC_Z         else 0.0,
                var_per_ch[self._CH_DEFLECT_FRONT].item()              if n_ch > self._CH_DEFLECT_FRONT else 0.0,
                var_per_ch[self._CH_DEFLECT_REAR].item()               if n_ch > self._CH_DEFLECT_REAR  else 0.0,
            )

            thr = self._ANOMALY_VARIANCE_THR

            # ── 5-class teacher decision ──────────────────────────────────
            scores = {
                0: 0.0,               # Normal: baseline
                1: steering_var,      # Steering
                2: suspension_var,    # Suspension
                3: bearing_var,       # Bearing
                4: brake_var,         # Brake
            }
            max_score = max(scores.values())

            if max_score < thr:
                teacher_id = 0        # Normal
            else:
                teacher_id = max(scores, key=scores.get)

            stats_list.append({
                "teacher_id":   int(teacher_id),
                "wear_score":   float(max(steering_var, suspension_var, bearing_var)),
                "instab_score": float(brake_var),
            })

        return stats_list
