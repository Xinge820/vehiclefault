"""
bge_m3Encoder_aps.py
====================
APS-domain drop-in replacement for HybridBGEEncoder.

Expert routing (6 experts matching the 6 fault classes):
    Expert 0 — Normal APS operation
    Expert 1 — Leakage fault
    Expert 2 — Compressor fault
    Expert 3 — Valve delay fault
    Expert 4 — Fluctuation fault
    Expert 5 — Circuit imbalance fault

APS sensor channel layout in feature tensor (INPUT_DIM=24):
    index  0 : time_s                           (log1p scaled) — condition
    index  1 : delta_t                          (log1p scaled) — condition
    index  2 : air_pressure_primary_bar         <- leakage / compressor / fluctuation
    index  3 : air_pressure_secondary_bar       <- leakage / imbalance / fluctuation
    index  4 : pressure_build_rate_bar_s        <- compressor
    index  5 : compressor_load                  <- compressor
    index  6 : brake_demand                     — condition
    index  7 : pressure_fluctuation             <- valve_delay / fluctuation
    index  8 : pressure_diff_bar                <- valve_delay / imbalance
    index  9 : vehicle_speed_m_s                — condition
    index 10 : steering_angle_deg               — dynamics
    index 11 : yaw_rate_deg_s                   <- valve_delay / imbalance
    index 12 : lateral_acc_m_s2                 — dynamics
    index 13 : longitudinal_acc_m_s2            <- leakage (reduced brake effectiveness)
    index 14 : suspension_deflection_front_mm   <- fluctuation
    index 15 : suspension_deflection_rear_mm    <- fluctuation
    index 16 : p1_trend        (EMA slope, primary pressure)
    index 17 : p2_trend        (EMA slope, secondary pressure)
    index 18 : pdiff_trend     (EMA slope, pressure_diff)
    index 19 : comp_trend      (EMA slope, compressor_load)
    index 20 : p1_roll_std     (rolling std, primary pressure, w=25)
    index 21 : fluct_roll_std  (rolling std, pressure_fluctuation, w=25)
    index 22 : p1_cumdrift     (cumulative normalized pressure drop)
    index 23 : brake_x_diff   (brake_demand × pressure_diff interaction)

After w_dim=2 skip (drop time_s and delta_t), sensor indices become 0-21
(0-13 = physical sensors, 14-21 = derived features).
Physical channel constants _CH_* reference indices 0-13 only.
"""

from __future__ import annotations

import torch

from src.modules.bge_m3Encoder_update import HybridBGEEncoder


class APSHybridBGEEncoder(HybridBGEEncoder):
    """
    Drop-in replacement for HybridBGEEncoder on Scania APS fault data.
    Inherits the full architecture; overrides domain-specific texts and
    the teacher routing heuristic.
    """

    # ── Concept texts (18 = 3 per expert × 6 experts) ───────────────────────
    _APS_CONCEPT_TEXTS: list[str] = [
        # ---- Expert-0: Normal operation (C0-C2) ----------------------------
        "Normal APS operation: both primary and secondary circuit pressures stable near "
        "target; compressor load follows expected duty cycle; brake demand events produce "
        "symmetric, well-damped pressure drops followed by normal recovery.",

        "Healthy air pressure system: primary and secondary circuit pressures track each "
        "other closely; pressure build rate consistent with compressor load; no persistent "
        "drift or oscillation in any APS channel across the sequence.",

        "Normal vehicle APS: all pressure signals within operating envelope; compressor "
        "load, brake demand, and pressure recovery timing follow expected coupled dynamics; "
        "vehicle dynamics consistent with APS state; no anomaly signature detected.",

        # ---- Expert-1: Leakage fault (C3-C5) --------------------------------
        "Air leakage fault: both primary and secondary circuit pressures drift downward "
        "continuously and independently of braking events; compressor load edges upward "
        "as it compensates; pressure drop is gradual and persistent throughout sequence.",

        "APS leakage: slow exponential pressure drop visible in both circuits "
        "simultaneously; leak is uncorrelated with brake demand; compressor load slightly "
        "elevated and noisy; reduced available brake pressure causes mild longitudinal "
        "deceleration deficit during braking.",

        "Pneumatic leakage signature: both circuit pressures trend negative over time "
        "even during idle periods; circuit pressure loss rate is consistent and symmetric; "
        "compressor compensation bump visible; vehicle braking effectiveness gradually "
        "decreasing as system pressure falls.",

        # ---- Expert-2: Compressor fault (C6-C8) -----------------------------
        "Compressor fault: compressor load channel shows gradual decay to 0.65-0.77 of "
        "normal operating level; primary and secondary pressures stable at idle but fail "
        "to recover fully after braking events due to reduced compressor output.",

        "APS compressor degradation: pressure recovery deficit appears after each brake "
        "event; compressor load trending downward from fault onset; pressure build rate "
        "reduced; sawtooth pattern visible in pressure signals after repeated braking; "
        "system increasingly unable to restore target pressure.",

        "Compressor capacity fault: stable pressure at idle but slow post-brake recovery; "
        "compressor load decays with moderate noise; each successive brake event leaves "
        "pressure slightly lower; delayed longitudinal deceleration onset as pressure "
        "deficit accumulates; subtle degradation pattern requires temporal context to detect.",

        # ---- Expert-3: Valve delay fault (C9-C11) ---------------------------
        "Valve delay fault: episodic pressure mismatch between primary and secondary "
        "circuits occurring exclusively during brake demand events; pressure_diff and "
        "pressure_fluctuation channels spike transiently at braking onset and release; "
        "quiet between events.",

        "APS valve timing anomaly: asymmetric circuit response during braking creates "
        "momentary pressure differential; brake-correlated pressure_diff spikes are the "
        "primary fault signature; yaw rate shows mild disturbance during severe events "
        "due to left/right braking imbalance; signals return to baseline between events.",

        "Valve response delay signature: pressure_fluctuation and pressure_diff channels "
        "elevated only when brake_demand is active; mismatch between delayed and "
        "non-delayed circuit response creates transient oscillations; fault requires "
        "detection of short-duration, brake-triggered pressure differential episodes.",

        # ---- Expert-4: Fluctuation fault (C12-C14) --------------------------
        "Pressure fluctuation fault: growing multi-frequency oscillation (3.5, 7, 12 Hz) "
        "superimposed on both pressure channels; amplitude ramps up from fault onset; "
        "pressure_fluctuation channel shows increasing variance; partially couples into "
        "suspension deflection sensors through pneumatic actuators.",

        "APS oscillation fault: progressive increase in pressure channel variance after "
        "fault onset; simultaneous multi-frequency components distinguish from normal "
        "brake-induced fluctuations; growing amplitude in suspension deflection channels "
        "provides additional cross-subsystem fingerprint for detection.",

        "Pneumatic fluctuation anomaly: self-excited pressure oscillations with growing "
        "amplitude starting from a specific onset time; oscillation frequency content "
        "(3-12 Hz band) is characteristic; pressure_fluctuation metric rises steadily; "
        "suspension deflection grows in parallel due to actuator coupling.",

        # ---- Expert-5: Circuit imbalance fault (C15-C17) --------------------
        "Circuit imbalance fault: secondary circuit pressure drifts progressively below "
        "primary circuit; pressure_diff_bar increases monotonically from fault onset; "
        "primary circuit remains near target while secondary drifts down 0.18-0.33 bar; "
        "left/right braking imbalance causes yaw buildup during brake events.",

        "APS secondary circuit degradation: asymmetric pressure loss affecting only the "
        "secondary circuit; pressure_diff channel shows sustained upward trend correlated "
        "with fault onset; yaw_rate channel shows brake-correlated disturbance as lateral "
        "force imbalance grows; primary circuit pressure unaffected.",

        "Circuit pressure imbalance: primary-secondary pressure differential grows "
        "from zero at normal to 0.18-0.33 bar at maximum fault severity; imbalance "
        "noise-modulated but trend is monotonically increasing; yaw disturbance during "
        "braking proportional to accumulated imbalance; requires trend detection over "
        "full sequence to distinguish from normal circuit bias.",
    ]

    # ── Pilot texts (one per expert, must match num_experts=6) ───────────────
    _APS_PILOT_TEXTS: list[str] = [
        "Expert0 Normal: all APS circuits healthy; pressure, compressor, and vehicle "
        "dynamics signals within normal operating envelope; no fault signature detected.",

        "Expert1 Leakage: continuous pressure drop in both circuits detected; leak "
        "independent of braking; compressor compensating; reduced brake effectiveness; "
        "system pressure declining over sequence.",

        "Expert2 Compressor: compressor load degrading; pressure stable at idle but "
        "fails to recover after braking; sawtooth deficit pattern after repeated brake "
        "events; compressor output capacity reduced.",

        "Expert3 ValveDelay: episodic pressure mismatch during brake events only; "
        "pressure_diff and fluctuation spike at braking; quiet between events; asymmetric "
        "valve response causing transient circuit imbalance.",

        "Expert4 Fluctuation: growing multi-frequency pressure oscillation from fault "
        "onset; amplitude ramps up over time; suspension excitation growing in parallel; "
        "characteristic 3-12 Hz frequency signature.",

        "Expert5 Imbalance: secondary circuit pressure drifting below primary; "
        "pressure_diff monotonically increasing; yaw disturbance during braking; "
        "primary circuit unaffected; left/right force imbalance developing.",
    ]

    # ── System prompt — kept short to minimise BGE backbone input length ─────
    # BGE backbone sees [B, Ls+2, d_llm] every forward pass (Ls = prompt tokens).
    # ~30 tokens here vs ~200 tokens gives ~6x faster backbone inference.
    _APS_SYSTEM_PROMPT: str = (
        "Domain: Scania APS fault diagnosis. "
        "Sensors: dual circuit pressure, compressor load, brake demand, "
        "fluctuation, speed, yaw, acceleration, suspension deflection. "
        "Route: Normal|Leakage|Compressor|ValveDelay|Fluctuation|Imbalance."
    )

    # ── Sensor channel indices AFTER w_dim=2 skip (0-based) ─────────────────
    _CH_P1        = 0    # air_pressure_primary_bar
    _CH_P2        = 1    # air_pressure_secondary_bar
    _CH_BUILD     = 2    # pressure_build_rate_bar_s
    _CH_COMP      = 3    # compressor_load
    _CH_BRAKE     = 4    # brake_demand
    _CH_FLUCT     = 5    # pressure_fluctuation
    _CH_DIFF      = 6    # pressure_diff_bar
    _CH_SPEED     = 7    # vehicle_speed_m_s
    _CH_STEER     = 8    # steering_angle_deg
    _CH_YAW       = 9    # yaw_rate_deg_s
    _CH_LAT_ACC   = 10   # lateral_acc_m_s2
    _CH_LONG_ACC  = 11   # longitudinal_acc_m_s2
    _CH_DEFL_F    = 12   # suspension_deflection_front_mm
    _CH_DEFL_R    = 13   # suspension_deflection_rear_mm

    _ANOMALY_VARIANCE_THR = 1.5

    # ─────────────────────────────────────────────────────────────────────────

    def __init__(self, configs, d_numerical_in: int = 256) -> None:
        super().__init__(configs, d_numerical_in)

        self.domain = "aps"
        self.w_dim  = 2   # skip time_s (0) and delta_t (1)

        self.concept_texts        = self._APS_CONCEPT_TEXTS
        self.pilot_texts          = self._APS_PILOT_TEXTS
        self.system_prompt_static = self._APS_SYSTEM_PROMPT

        assert len(self.pilot_texts) == self.num_experts, (
            f"[APSHybridBGEEncoder] len(pilot_texts)={len(self.pilot_texts)} "
            f"must equal num_experts={self.num_experts}. "
            f"Set num_experts=6 in model config."
        )

        self._init_concepts()

        print(
            "[APSHybridBGEEncoder] APS-specific texts and teacher logic active. "
            f"num_experts={self.num_experts}, w_dim={self.w_dim}"
        )

    # ── APS teacher routing ───────────────────────────────────────────────────
    @torch.no_grad()
    def _calc_stats_enriched(
        self,
        x_patches: torch.Tensor,
        y_rul=None,       # unused for APS; kept for API compatibility
        labels=None,      # GT class labels (0-5); used during training
    ) -> list[dict]:
        """
        APS teacher: assigns each sample to one of 6 routing experts.

        Training mode: uses GT labels directly (perfect routing).
        Inference mode: variance + trend heuristic over APS sensor channels.

        Parameters
        ----------
        x_patches : Tensor, shape (B, N, C, P)
        labels    : LongTensor shape (B,) or None

        Returns
        -------
        List of dicts with keys: teacher_id, wear_score, instab_score
        """
        x = x_patches.detach()
        B, N, C, P = x.shape

        # ── Training: use GT labels directly ─────────────────────────────
        if labels is not None:
            stats_list: list[dict] = []
            for i in range(B):
                lbl = int(labels[i].item())
                stats_list.append({
                    "teacher_id":   lbl,
                    "wear_score":   float(lbl > 0),
                    "instab_score": float(lbl in (1, 5)),  # leakage or imbalance
                })
            return stats_list

        # ── Inference: APS variance + trend heuristic ────────────────────
        x_seq = x.permute(0, 1, 3, 2).reshape(B, N * P, C)
        stats_list = []

        for i in range(B):
            seq = x_seq[i]                           # (L, C)

            valid_mask = (seq > -90.0).all(dim=-1)   # exclude padding
            valid_seq  = seq[valid_mask]              # (V, C)

            if valid_seq.shape[0] < 10:
                stats_list.append({
                    "teacher_id":   0,
                    "wear_score":   0.0,
                    "instab_score": 0.0,
                })
                continue

            sensors  = valid_seq[:, self.w_dim:]     # (V, 14)
            n_ch     = sensors.shape[1]
            V        = sensors.shape[0]
            q        = max(1, V // 4)

            var_ch = sensors.var(dim=0)              # (14,) channel variances

            def _var(ch): return var_ch[ch].item() if n_ch > ch else 0.0
            def _mean_first(ch): return sensors[:q, ch].mean().item() if n_ch > ch else 0.0
            def _mean_last(ch):  return sensors[-q:, ch].mean().item() if n_ch > ch else 0.0

            # Expert 1 — Leakage: both circuits trending down (end < start)
            p1_trend = _mean_last(self._CH_P1) - _mean_first(self._CH_P1)
            p2_trend = _mean_last(self._CH_P2) - _mean_first(self._CH_P2)
            leakage_score = max(0.0, -(p1_trend + p2_trend) / 2.0)

            # Expert 2 — Compressor: comp_load trending down AND variance elevated
            comp_drop    = _mean_first(self._CH_COMP) - _mean_last(self._CH_COMP)
            comp_score   = max(0.0, comp_drop) * 0.6 + _var(self._CH_COMP) * 0.3

            # Expert 3 — Valve delay: pressure_diff AND fluctuation variance high
            valve_score  = _var(self._CH_DIFF) + _var(self._CH_FLUCT)

            # Expert 4 — Fluctuation: fluctuation variance elevated in later half
            fluct_var_late  = sensors[V // 2:, self._CH_FLUCT].var().item() if n_ch > self._CH_FLUCT else 0.0
            fluct_var_early = sensors[:V // 2, self._CH_FLUCT].var().item() if n_ch > self._CH_FLUCT else 0.0
            fluct_score  = max(0.0, fluct_var_late - fluct_var_early) + _var(self._CH_DEFL_F) * 0.4

            # Expert 5 — Circuit imbalance: pressure_diff mean trending up
            diff_trend   = _mean_last(self._CH_DIFF) - _mean_first(self._CH_DIFF)
            imb_score    = max(0.0, diff_trend) + _var(self._CH_YAW) * 0.3

            thr = self._ANOMALY_VARIANCE_THR

            scores = {
                0: 0.0,            # Normal
                1: leakage_score,  # Leakage
                2: comp_score,     # Compressor
                3: valve_score,    # Valve delay
                4: fluct_score,    # Fluctuation
                5: imb_score,      # Circuit imbalance
            }
            max_score = max(scores.values())

            teacher_id = 0 if max_score < thr else max(scores, key=scores.get)

            stats_list.append({
                "teacher_id":   int(teacher_id),
                "wear_score":   float(leakage_score + comp_score),
                "instab_score": float(valve_score + imb_score),
            })

        return stats_list
