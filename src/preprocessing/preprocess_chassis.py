"""
preprocess_chassis.py
=====================
Preprocesses the simulated chassis-fault long-format CSV for
5-class fault classification:

    0  normal
    1  steering_fault
    2  suspension_fault
    3  bearing_fault
    4  brake_fault

Feature layout per time-step  (INPUT_DIM = 12):
    [0]    time_s         — log1p scaled
    [1]    Δt             — log1p scaled, reset at sequence boundary
    [2-11] 10 sensors     — StandardScaler
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple

# ── Column names ─────────────────────────────────────────────────────────────
VID_COL  = "sequence_id"
TIME_COL = "time_s"

SENSOR_COLS: List[str] = [
    "speed_m_s",
    "steering_angle_deg",
    "yaw_rate_deg_s",
    "acc_x_m_s2",
    "acc_y_m_s2",
    "acc_z_m_s2",
    "brake_pressure",
    "bearing_vibration",
    "deflection_front_mm",
    "deflection_rear_mm",
]

INPUT_DIM = len(SENSOR_COLS) + 2   # time + Δt + 10 sensors

LABEL_TO_INT: Dict[str, int] = {
    "normal":           0,
    "steering_fault":   1,
    "suspension_fault": 2,
    "bearing_fault":    3,
    "brake_fault":      4,
}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
NUM_CLASSES  = len(LABEL_TO_INT)

# Patch parameters — keep consistent with model init
PATCH_LEN   = 8
STRIDE      = 8
MAX_PATCHES = 32
PAD_VALUE   = -99.0


class ChassisPreprocessor:
    """
    Converts long-format chassis CSV into (N, C, P) patches for
    ScaniaFaultModel with task='classification'.

    Public API:
        fit(df)                          — fit StandardScaler on training data
        build_patches(seq)               — (T, C) → (N, C, P), mask
        build_vehicle_sequences(df)      — parse CSV into list of vehicle dicts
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

        self.sensor_scaler = StandardScaler()
        self.is_fitted     = False

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> None:
        vals = df[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        self.sensor_scaler.fit(vals)
        self.is_fitted = True
        print(
            f"[ChassisPreprocessor] fitted on {len(df)} rows, "
            f"{df[VID_COL].nunique()} sequences, input_dim={INPUT_DIM}"
        )

    # ── Feature matrix ────────────────────────────────────────────────────────
    def _build_features(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")

        df_sorted = df.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

        # Sensors — StandardScaler
        sensor_vals   = df_sorted[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        sensor_scaled = self.sensor_scaler.transform(sensor_vals)

        # Time channel — log1p
        time_vals = df_sorted[TIME_COL].to_numpy(dtype=np.float32)
        time_raw  = time_vals.reshape(-1, 1).copy()
        time_np   = np.log1p(time_vals).reshape(-1, 1)

        # Δt — log1p, reset at sequence boundaries
        delta_t = np.zeros_like(time_np, dtype=np.float32)
        if len(time_vals) > 1:
            delta_t[1:, 0] = time_vals[1:] - time_vals[:-1]
            vids    = df_sorted[VID_COL].to_numpy()
            new_seq = np.concatenate(([True], vids[1:] != vids[:-1]))
            delta_t[new_seq, 0] = 0.0
        delta_t = np.log1p(np.clip(delta_t, 0.0, None))

        # Concatenate: [time | Δt | sensors] → (N, 12)
        feat = np.concatenate([time_np, delta_t, sensor_scaled], axis=1).astype(np.float32)
        return df_sorted, feat, time_raw

    # ── Patch utilities ───────────────────────────────────────────────────────
    def _sequence_to_patches(
        self, seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(T, C) → (N, P, C) patches + (N,) mask."""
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
            chunk          = padded[i * S : i * S + P]
            patches[i]     = chunk
            token_mask[i]  = 0 if np.all(chunk == PAD_VALUE) else 1

        return patches, token_mask

    def build_patches(
        self, seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(T, C) → (N, C, P) patches + (N,) mask."""
        patches, mask = self._sequence_to_patches(seq)
        return np.transpose(patches, (0, 2, 1)).astype(np.float32), mask.astype(np.int64)

    # ── Vehicle sequence builder ──────────────────────────────────────────────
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
            label_int : int  — fault class 0-4
            label_str : str
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")

        df_sorted, feat_all, _ = self._build_features(df)
        vehicles: List[Dict]   = []

        for vid, grp in df_sorted.groupby(VID_COL, sort=False):
            rows      = grp.index.to_numpy()
            lbl_str   = str(grp["label"].iloc[0])
            label_int = LABEL_TO_INT.get(lbl_str, 0)

            vehicles.append({
                "vid":       int(vid),
                "seq":       feat_all[rows],          # (T, INPUT_DIM)
                "label_int": label_int,
                "label_str": lbl_str,
            })

        per_class = np.bincount(
            [v["label_int"] for v in vehicles], minlength=NUM_CLASSES
        )
        print(
            f"[build_vehicle_sequences] mode={mode}, n={len(vehicles)}\n"
            + "  " + "  ".join(
                f"{INT_TO_LABEL[i]}:{per_class[i]}" for i in range(NUM_CLASSES)
            )
        )
        return vehicles
