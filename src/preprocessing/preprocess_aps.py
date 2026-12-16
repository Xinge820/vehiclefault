"""
preprocess_aps.py
=================
Preprocesses the simulated Scania APS (Air Pressure System) long-format CSV
for 6-class fault classification:

    0  normal
    1  leakage_fault
    2  compressor_fault
    3  valve_delay_fault
    4  fluctuation_fault
    5  circuit_imbalance_fault

Feature layout per time-step  (INPUT_DIM = 24):
    [0]     time_s                         — log1p scaled
    [1]     delta_t                        — log1p scaled, reset at sequence boundary
    [2-15]  14 sensor signals              — RobustScaler
    [16-23] 8 derived temporal features   — RobustScaler
              [16] p1_trend        EMA fast-slow slope, primary pressure
              [17] p2_trend        EMA fast-slow slope, secondary pressure
              [18] pdiff_trend     EMA fast-slow slope, pressure_diff
              [19] comp_trend      EMA fast-slow slope, compressor_load (span 5/25)
              [20] p1_roll_std     rolling std of primary pressure (w=25)
              [21] fluct_roll_std  rolling std of pressure_fluctuation (w=25)
              [22] p1_cumdrift     cumulative normalized pressure drop from seq start
              [23] brake_x_diff   brake_demand × pressure_diff (interaction term)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# ── Column names ──────────────────────────────────────────────────────────────
VID_COL  = "sequence_id"
TIME_COL = "time_s"

SENSOR_COLS: List[str] = [
    # APS signals
    "air_pressure_primary_bar",
    "air_pressure_secondary_bar",
    "pressure_build_rate_bar_s",
    "compressor_load",
    "brake_demand",
    "pressure_fluctuation",
    "pressure_diff_bar",
    # Vehicle dynamics signals
    "vehicle_speed_m_s",
    "steering_angle_deg",
    "yaw_rate_deg_s",
    "lateral_acc_m_s2",
    "longitudinal_acc_m_s2",
    "suspension_deflection_front_mm",
    "suspension_deflection_rear_mm",
]

DERIVED_DIM = 8
INPUT_DIM   = len(SENSOR_COLS) + 2 + DERIVED_DIM  # time_s + delta_t + 14 sensors + 8 derived = 24

LABEL_TO_INT: Dict[str, int] = {
    "normal":                 0,
    "leakage_fault":          1,
    "compressor_fault":       2,
    "valve_delay_fault":      3,
    "fluctuation_fault":      4,
    "circuit_imbalance_fault":5,
}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
NUM_CLASSES  = len(LABEL_TO_INT)

# Patch parameters — non-overlapping, consistent with run_baselines.py
PATCH_LEN   = 10
STRIDE      = 10
MAX_PATCHES = 50
PAD_VALUE   = -99.0


class APSPreprocessor:
    """
    Converts long-format APS CSV into (N, C, P) patches for
    ScaniaFaultModel with task='classification'.

    Public API
    ----------
    fit(df)                        — fit scalers on training data
    build_patches(seq)             — (T, C) -> (N, C, P), mask
    build_vehicle_sequences(df)    — parse CSV into list of sequence dicts
    """

    def __init__(
        self,
        patch_len:   int = PATCH_LEN,
        stride:      int = STRIDE,
        max_patches: int = MAX_PATCHES,
    ) -> None:
        self.patch_len       = patch_len
        self.stride          = stride
        self.max_patches     = max_patches
        self.total_input_len = (max_patches - 1) * stride + patch_len

        # RobustScaler uses median + IQR: fault-induced outliers in the training
        # split do not corrupt the normalization statistics.
        self.sensor_scaler  = RobustScaler()
        self.derived_scaler = RobustScaler()
        self.is_fitted      = False

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> None:
        df_sorted = df.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

        sensor_vals = df_sorted[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        self.sensor_scaler.fit(sensor_vals)

        derived_vals = self._compute_derived_block(df_sorted)
        self.derived_scaler.fit(derived_vals)

        self.is_fitted = True
        print(
            f"[APSPreprocessor] fitted on {len(df)} rows, "
            f"{df[VID_COL].nunique()} sequences, input_dim={INPUT_DIM}"
        )

    # ── Derived feature block ─────────────────────────────────────────────────
    @staticmethod
    def _compute_derived_block(df_sorted: pd.DataFrame) -> np.ndarray:
        """
        Compute 8 temporal derived features in a vectorised way using
        pandas groupby+transform so that each sequence is processed
        independently (no cross-sequence leakage).

        Returns ndarray of shape (N, 8).
        """
        grp = df_sorted.groupby(VID_COL, sort=False)

        def _ema_slope(col: str, span_f: int = 10, span_s: int = 50) -> np.ndarray:
            fast = grp[col].transform(
                lambda x: x.ewm(span=span_f, adjust=False).mean()
            )
            slow = grp[col].transform(
                lambda x: x.ewm(span=span_s, adjust=False).mean()
            )
            return (fast - slow).to_numpy(dtype=np.float32)

        def _roll_std(col: str, w: int = 25) -> np.ndarray:
            return grp[col].transform(
                lambda x: x.rolling(w, min_periods=3).std().fillna(0.0)
            ).to_numpy(dtype=np.float32)

        def _cumdrift(col: str) -> np.ndarray:
            def _per(x: pd.Series) -> pd.Series:
                vals = x.to_numpy(dtype=np.float32)
                drift = vals - float(vals[0])
                denom = np.arange(len(vals), dtype=np.float32) + 1.0
                return pd.Series(drift / denom, index=x.index)
            return grp[col].transform(_per).to_numpy(dtype=np.float32)

        brake_x_diff = (
            df_sorted["brake_demand"].fillna(0.0)
            * df_sorted["pressure_diff_bar"].fillna(0.0)
        ).to_numpy(dtype=np.float32)

        return np.column_stack([
            _ema_slope("air_pressure_primary_bar"),           # [16] p1 trend
            _ema_slope("air_pressure_secondary_bar"),          # [17] p2 trend
            _ema_slope("pressure_diff_bar"),                   # [18] pdiff trend
            _ema_slope("compressor_load", span_f=5, span_s=25), # [19] comp trend
            _roll_std("air_pressure_primary_bar"),             # [20] p1 roll std
            _roll_std("pressure_fluctuation"),                 # [21] fluct roll std
            _cumdrift("air_pressure_primary_bar"),             # [22] p1 cumdrift
            brake_x_diff,                                      # [23] brake×diff
        ])

    # ── Feature matrix ────────────────────────────────────────────────────────
    def _build_features(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")

        df_sorted = df.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

        # Sensors — RobustScaler
        sensor_vals   = df_sorted[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        sensor_scaled = self.sensor_scaler.transform(sensor_vals)

        # Derived features — RobustScaler
        derived_vals   = self._compute_derived_block(df_sorted)
        derived_scaled = self.derived_scaler.transform(derived_vals)

        # Time channel — log1p
        time_vals = df_sorted[TIME_COL].to_numpy(dtype=np.float32)
        time_raw  = time_vals.reshape(-1, 1).copy()
        time_np   = np.log1p(time_vals).reshape(-1, 1)

        # Delta-t — log1p, reset at sequence boundaries
        delta_t = np.zeros_like(time_np, dtype=np.float32)
        if len(time_vals) > 1:
            delta_t[1:, 0] = time_vals[1:] - time_vals[:-1]
            vids    = df_sorted[VID_COL].to_numpy()
            new_seq = np.concatenate(([True], vids[1:] != vids[:-1]))
            delta_t[new_seq, 0] = 0.0
        delta_t = np.log1p(np.clip(delta_t, 0.0, None))

        # Concatenate: [time | delta_t | sensors | derived] -> (N, 24)
        feat = np.concatenate(
            [time_np, delta_t, sensor_scaled, derived_scaled], axis=1
        ).astype(np.float32)
        return df_sorted, feat, time_raw

    # ── Patch utilities ───────────────────────────────────────────────────────
    def _sequence_to_patches(
        self, seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(T, C) -> (N, P, C) patches + (N,) mask."""
        T_real, C  = seq.shape
        P, S, N    = self.patch_len, self.stride, self.max_patches
        target_len = self.total_input_len

        padded = np.full((target_len, C), PAD_VALUE, dtype=np.float32)
        if T_real >= target_len:
            padded[:] = seq[-target_len:]
        else:
            padded[-T_real:] = seq

        patches    = np.zeros((N, P, C), dtype=np.float32)
        token_mask = np.zeros((N,),      dtype=np.int64)
        for i in range(N):
            chunk         = padded[i * S : i * S + P]
            patches[i]    = chunk
            token_mask[i] = 0 if np.all(chunk == PAD_VALUE) else 1

        return patches, token_mask

    def build_patches(
        self, seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(T, C) -> (N, C, P) patches + (N,) mask."""
        patches, mask = self._sequence_to_patches(seq)
        return np.transpose(patches, (0, 2, 1)).astype(np.float32), mask.astype(np.int64)

    # ── Sequence builder ──────────────────────────────────────────────────────
    def build_vehicle_sequences(
        self,
        df: pd.DataFrame,
        mode: str = "train",
    ) -> List[Dict]:
        """
        Parse long-format CSV into per-sequence dicts.

        Each dict:
            vid       : int
            seq       : (T, INPUT_DIM) float32
            label_int : int  — fault class 0-5
            label_str : str
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")

        df_sorted, feat_all, _ = self._build_features(df)
        sequences: List[Dict]  = []

        for vid, grp in df_sorted.groupby(VID_COL, sort=False):
            rows      = grp.index.to_numpy()
            lbl_str   = str(grp["label"].iloc[0])
            label_int = LABEL_TO_INT.get(lbl_str, 0)

            sequences.append({
                "vid":       int(vid),
                "seq":       feat_all[rows],      # (T, INPUT_DIM)
                "label_int": label_int,
                "label_str": lbl_str,
            })

        per_class = np.bincount(
            [v["label_int"] for v in sequences], minlength=NUM_CLASSES
        )
        print(
            f"[build_vehicle_sequences] mode={mode}, n={len(sequences)}\n"
            + "  " + "  ".join(
                f"{INT_TO_LABEL[i]}:{per_class[i]}" for i in range(NUM_CLASSES)
            )
        )
        return sequences
