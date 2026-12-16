#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scania APS (Air Pressure System) Time-Series Simulation Data Generator
=======================================================================

Purpose
-------
Generate physically-interpretable time-series data for training and validating
fault-detection models on a simulated Scania R-series air pressure system.

Physical models
---------------
* **Scania R 4x2** vehicle constants (mass, wheelbase, suspension, tyre).
* **APS dual-circuit simulation**: pressure build/drop ODE driven by compressor
  load and brake demand.
* **Kinematic single-track (bicycle) model**: yaw rate, lateral and longitudinal
  acceleration from a stochastic drive scenario.
* **2-DOF quarter-car model** (sprung / unsprung mass, spring, damper, tyre):
  ISO 8608 Class-C road roughness excitation -> suspension deflection signals.
* **Five fault modes** injected after a random onset time, each with its own
  cross-subsystem coupling fingerprint.

Observable output columns
-------------------------
APS signals:
  air_pressure_primary_bar, air_pressure_secondary_bar,
  pressure_build_rate_bar_s, compressor_load, brake_demand,
  pressure_fluctuation, pressure_diff_bar

Vehicle dynamics signals:
  vehicle_speed_m_s, steering_angle_deg, yaw_rate_deg_s,
  lateral_acc_m_s2, longitudinal_acc_m_s2,
  suspension_deflection_front_mm, suspension_deflection_rear_mm

Latent columns (excluded by default; use --include_latent to keep):
  leakage_rate_bar_s, valve_response_delay_s, fault_active

Sequence label:
  label  (normal / leakage_fault / compressor_fault /
          valve_delay_fault / fluctuation_fault / circuit_imbalance_fault)
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


# ===========================================================================
# Scania R 4x2 Physical Constants
# ===========================================================================
_M       = 20_000.0      # gross vehicle mass [kg]
_WB      = 3.9           # wheelbase [m]
_L_F     = 1.56          # front axle to centre-of-gravity [m]
_L_R     = 2.34          # rear axle to centre-of-gravity [m]
_I_Z     = 85_000.0      # yaw moment of inertia [kg*m^2]
_C_F     = 200_000.0     # front axle cornering stiffness [N/rad]
_C_R     = 380_000.0     # rear axle cornering stiffness [N/rad]
_K_S     = 200_000.0     # suspension spring stiffness (per axle) [N/m]
_C_S     = 22_000.0      # suspension damper coefficient [N*s/m]
_K_T     = 1_000_000.0   # tyre vertical stiffness [N/m]
_M_S     = 18_000.0      # sprung mass [kg]  (~90% of _M)
_M_U     = 2_000.0       # unsprung mass [kg] (~10% of _M)
_APS_TARGET = 8.5        # nominal APS target pressure [bar]


# ===========================================================================
# Labels / Config
# ===========================================================================

DEFAULT_LABELS = [
    "normal",
    "leakage_fault",
    "compressor_fault",
    "valve_delay_fault",
    "fluctuation_fault",
    "circuit_imbalance_fault",
]


@dataclass
class SequenceConfig:
    """Per-sequence simulation configuration."""
    seq_len: int = 500
    sample_rate_hz: float = 50.0
    base_pressure_bar: float = 5.5
    target_pressure_bar: float = _APS_TARGET
    seed: int = 42


# ===========================================================================
# Utilities
# ===========================================================================

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def smooth_step(x: np.ndarray, center: float, width: float) -> np.ndarray:
    """Smooth step function used to simulate natural pressure events."""
    return 1.0 / (1.0 + np.exp(-(x - center) / max(width, 1e-6)))


def generate_brake_demand(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate 1-4 smooth brake-demand pulses over the sequence."""
    demand = np.zeros_like(t)
    n_events = int(rng.integers(1, 5))
    for _ in range(n_events):
        start    = float(rng.uniform(1.0, max(1.5, t[-1] - 2.0)))
        duration = float(rng.uniform(0.4, 1.8))
        amp      = float(rng.uniform(0.2, 1.0))
        rise = smooth_step(t, start, 0.05)
        fall = smooth_step(t, start + duration, 0.05)
        demand += amp * np.clip(rise - fall, 0.0, 1.0)
    return np.clip(demand, 0.0, 1.0)


def apply_delay(signal: np.ndarray, delay_steps: int) -> np.ndarray:
    """Apply an integer-sample delay to a signal (valve/actuator latency model)."""
    if delay_steps <= 0:
        return signal.copy()
    delayed = np.zeros_like(signal)
    delayed[delay_steps:] = signal[:-delay_steps]
    return delayed


# ===========================================================================
# Vehicle Dynamics Helpers
# ===========================================================================

def _generate_drive_scenario(
    t: np.ndarray,
    brake_demand: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a longitudinal speed profile and steering angle trajectory.

    Parameters
    ----------
    t            : time array [s]
    brake_demand : normalised brake demand [0, 1]
    rng          : random number generator

    Returns
    -------
    v_x   : longitudinal speed [m/s]
    delta : front-wheel steering angle [rad]
    """
    n  = len(t)
    dt = t[1] - t[0]

    # --- Speed profile ---
    # Initial cruise speed: 43-79 km/h (typical Scania urban/suburban duty)
    v0 = float(rng.uniform(12.0, 22.0))
    v_x = np.zeros(n)
    v_x[0] = v0

    # Max braking deceleration limited by APS (~3.5 m/s^2 at full system pressure)
    a_brake_max = 3.5
    # Gentle proportional cruise-control restoration towards v0
    k_cruise = 0.3

    for i in range(1, n):
        a_brake  = -a_brake_max * brake_demand[i]
        a_cruise = k_cruise * (v0 - v_x[i - 1])
        a_total  = a_cruise + a_brake + float(rng.normal(0.0, 0.05))
        v_x[i]   = max(2.0, v_x[i - 1] + a_total * dt)

    # --- Steering angle ---
    # Mostly straight driving with occasional lane-change events
    delta = np.zeros(n)
    n_turns = int(rng.integers(1, 4))
    for _ in range(n_turns):
        t_start  = float(rng.uniform(0.5, t[-1] - 1.0))
        duration = float(rng.uniform(0.5, 2.0))
        amp_rad  = float(rng.uniform(0.01, 0.04))  # 0.6 deg - 2.3 deg
        omega    = float(rng.uniform(0.5, 1.5)) * 2 * np.pi
        mask = (t >= t_start) & (t < t_start + duration)
        delta[mask] += amp_rad * np.sin(omega * (t[mask] - t_start))

    # Small road-following steering noise
    delta += rng.normal(0.0, 0.002, n)

    return v_x, delta


def _simulate_vehicle_dynamics(
    t: np.ndarray,
    v_x: np.ndarray,
    delta: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Kinematic single-track (bicycle) model.

    psi_dot = v_x * delta / WB      (yaw rate, rad/s)
    a_y     = v_x * psi_dot          (lateral acceleration, m/s^2)
    a_x     = d(v_x)/dt              (longitudinal acceleration, m/s^2)

    Returns
    -------
    yaw_rate_deg_s : yaw rate [deg/s]
    lat_acc_m_s2   : lateral acceleration [m/s^2]
    long_acc_m_s2  : longitudinal acceleration [m/s^2]
    """
    n = len(t)

    yaw_rate = v_x * delta / _WB      # rad/s
    lat_acc  = v_x * yaw_rate         # m/s^2
    long_acc = np.gradient(v_x, dt)   # m/s^2

    # IMU sensor noise (realistic truck-grade MEMS)
    yaw_rate += rng.normal(0.0, 0.008, n)   # ~0.5 deg/s RMS
    lat_acc  += rng.normal(0.0, 0.05,  n)   # ~0.05 m/s^2 RMS
    long_acc += rng.normal(0.0, 0.08,  n)   # ~0.08 m/s^2 RMS

    return np.degrees(yaw_rate), lat_acc, long_acc


def _simulate_quarter_car(
    t: np.ndarray,
    v_x: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    2-DOF quarter-car model with ISO 8608 Class-C road excitation.

    Equations of motion
    -------------------
    m_s * z_s'' = -k_s*(z_s - z_u) - c_s*(z_s' - z_u')
    m_u * z_u'' =  k_s*(z_s - z_u) + c_s*(z_s' - z_u') - k_t*(z_u - z_r)

    Road model: road velocity = v_x * (dz_r/dx), where the road slope
    (dz_r/dx) is generated as scaled white noise (ISO 8608 Class C).

    Numerical stability: omega_u = sqrt(k_t/m_u) ~ 22 rad/s,
    Euler stability bound 2/omega_u ~ 0.09 s >> dt = 0.02 s. No sub-stepping needed.

    Returns
    -------
    defl_front_mm, defl_rear_mm : suspension deflection (z_s - z_u) [mm]
    """
    n = len(t)

    # ISO 8608 Class C road roughness: road velocity scales with sqrt(v_x)
    road_sigma = 0.0025    # [m] amplitude per sqrt(m/s)
    road_slope = rng.normal(0.0, 1.0, n)
    z_r_vel = road_sigma * road_slope * np.sqrt(np.maximum(v_x, 1.0))
    z_r = np.cumsum(z_r_vel) * dt    # road height profile [m]

    # Rear axle sees the same road profile delayed by wheelbase / mean speed
    mean_speed    = float(np.maximum(v_x.mean(), 1.0))
    delay_samples = int(np.clip(round(_WB / mean_speed / dt), 1, n - 1))
    z_r_rear = apply_delay(z_r, delay_samples)

    # Euler integration - front and rear quarter-car
    zs_f, dzs_f, zu_f, dzu_f = 0.0, 0.0, 0.0, 0.0
    zs_r, dzs_r, zu_r, dzu_r = 0.0, 0.0, 0.0, 0.0
    defl_front = np.zeros(n)
    defl_rear  = np.zeros(n)

    for i in range(1, n):
        # Front axle
        F_sd_f = _K_S * (zs_f - zu_f) + _C_S * (dzs_f - dzu_f)
        F_t_f  = _K_T * (zu_f - z_r[i])
        ddz_sf = -F_sd_f / _M_S
        ddz_uf = (F_sd_f - F_t_f) / _M_U
        dzs_f += ddz_sf * dt;  dzu_f += ddz_uf * dt
        zs_f  += dzs_f  * dt;  zu_f  += dzu_f  * dt
        defl_front[i] = (zs_f - zu_f) * 1000.0   # m -> mm

        # Rear axle
        F_sd_r = _K_S * (zs_r - zu_r) + _C_S * (dzs_r - dzu_r)
        F_t_r  = _K_T * (zu_r - z_r_rear[i])
        ddz_sr = -F_sd_r / _M_S
        ddz_ur = (F_sd_r - F_t_r) / _M_U
        dzs_r += ddz_sr * dt;  dzu_r += ddz_ur * dt
        zs_r  += dzs_r  * dt;  zu_r  += dzu_r  * dt
        defl_rear[i] = (zs_r - zu_r) * 1000.0    # m -> mm

    # Suspension displacement sensor noise (~0.3 mm RMS)
    defl_front += rng.normal(0.0, 0.3, n)
    defl_rear  += rng.normal(0.0, 0.3, n)

    return defl_front, defl_rear


# ===========================================================================
# Normal-Sequence Simulation
# ===========================================================================

def simulate_normal_sequence(cfg: SequenceConfig, rng: np.random.Generator) -> pd.DataFrame:
    """
    Simulate one normal-operating window covering APS + vehicle dynamics.

    Elevated and non-stationary background noise so that fault signals must
    overcome realistic variability. Confounding patterns (compressor hiccups,
    secondary drifts, pressure bursts) are injected into normal sequences to
    increase inter-class confusion and prevent models from using simple static
    thresholds.
    """
    dt = 1.0 / cfg.sample_rate_hz
    t  = np.arange(cfg.seq_len) * dt

    # ------------------------------------------------------------------
    # 1. APS subsystem
    # ------------------------------------------------------------------
    compressor_load  = np.clip(1.2 - smooth_step(t, 2.8, 0.9), 0.15, 1.0)
    compressor_load += rng.normal(0.0, 0.055, cfg.seq_len)
    compressor_load  = np.clip(compressor_load, 0.0, 1.0)

    # Confounding pattern A: 0-3 brief compressor load dips (partial compressor_fault mimic)
    n_hiccups = int(rng.integers(0, 4))
    for _ in range(n_hiccups):
        hs = int(rng.integers(20, cfg.seq_len - 20))
        hd = int(rng.integers(8, 28))
        hv = float(rng.uniform(0.05, 0.20))
        compressor_load[hs:hs + hd] = np.clip(
            compressor_load[hs:hs + hd] - hv, 0.0, 1.0
        )

    brake_demand = generate_brake_demand(t, rng)

    primary   = np.zeros(cfg.seq_len)
    secondary = np.zeros(cfg.seq_len)
    primary[0]   = cfg.base_pressure_bar + float(rng.uniform(-0.20, 0.20))
    secondary[0] = cfg.base_pressure_bar + float(rng.uniform(-0.20, 0.20))

    leakage_rate  = np.full(cfg.seq_len, 0.010 + float(rng.uniform(0.0, 0.008)))
    valve_delay_s = np.full(cfg.seq_len, 0.04  + float(rng.uniform(0.0, 0.04)))
    fluctuation   = np.zeros(cfg.seq_len)
    secondary_bias = float(rng.uniform(-0.15, 0.15))

    # Larger random walk: more road/load disturbance
    rw_scale = float(rng.uniform(0.010, 0.025))
    rw = np.cumsum(rng.normal(0.0, rw_scale, cfg.seq_len)) * dt

    # Confounding pattern B: occasional slow secondary drift (circuit_imbalance mimic)
    secondary_confound = np.zeros(cfg.seq_len)
    if rng.random() < 0.35:
        ds   = int(rng.integers(60, cfg.seq_len - 50))
        ddur = int(rng.integers(30, 80))
        damp = float(rng.uniform(0.06, 0.18))
        end  = min(ds + ddur, cfg.seq_len)
        secondary_confound[ds:end] = np.linspace(0.0, -damp, end - ds)

    # Confounding pattern C: brief pressure burst (fluctuation_fault mimic)
    fluct_confound = np.zeros(cfg.seq_len)
    if rng.random() < 0.30:
        bs   = int(rng.integers(40, cfg.seq_len - 30))
        bdur = int(rng.integers(12, 35))
        bamp = float(rng.uniform(0.010, 0.022))
        bt   = np.arange(min(bdur, cfg.seq_len - bs))
        fluct_confound[bs:bs + len(bt)] = bamp * np.sin(2 * np.pi * 4.0 * bt * dt)

    # Non-stationary noise envelope: noise level drifts slowly over the sequence
    noise_envelope = 0.030 + 0.012 * np.sin(2 * np.pi * t / (t[-1] * 0.8 + 1e-6))

    for i in range(1, cfg.seq_len):
        build_gain_p = 0.85 * compressor_load[i] * max(cfg.target_pressure_bar - primary[i - 1],   0.0)
        build_gain_s = 0.80 * compressor_load[i] * max(cfg.target_pressure_bar - secondary[i - 1], 0.0)
        brake_drop_p = 0.55 * brake_demand[i]
        brake_drop_s = 0.48 * brake_demand[i]
        noise_p = float(rng.normal(0.0, noise_envelope[i]))
        noise_s = float(rng.normal(0.0, noise_envelope[i]))
        wav = 0.06 * math.sin(2 * math.pi * 0.8 * t[i]) + 0.04 * math.sin(2 * math.pi * 1.6 * t[i])

        primary[i]   = (primary[i - 1]   + dt * (build_gain_p - brake_drop_p - leakage_rate[i])
                        + noise_p + wav + rw[i] + fluct_confound[i])
        secondary[i] = (secondary[i - 1] + dt * (build_gain_s - brake_drop_s - leakage_rate[i])
                        + noise_s + wav + secondary_bias * 0.02 + rw[i] * 0.9
                        + secondary_confound[i])

        primary[i]   = float(np.clip(primary[i],   3.5, 11.5))
        secondary[i] = float(np.clip(secondary[i], 3.5, 11.5))
        fluctuation[i] = abs(noise_p - noise_s) + abs(wav)

    build_rate    = np.gradient(primary, dt)
    pressure_diff = np.abs(primary - secondary)

    # ------------------------------------------------------------------
    # 2. Vehicle dynamics subsystem
    # ------------------------------------------------------------------
    v_x, delta = _generate_drive_scenario(t, brake_demand, rng)
    yaw_rate_deg_s, lat_acc_m_s2, long_acc_m_s2 = _simulate_vehicle_dynamics(
        t, v_x, delta, dt, rng
    )
    defl_front_mm, defl_rear_mm = _simulate_quarter_car(t, v_x, dt, rng)

    # ------------------------------------------------------------------
    # 3. Assemble DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame({
        "time_s":                          t,
        "air_pressure_primary_bar":        primary,
        "air_pressure_secondary_bar":      secondary,
        "pressure_build_rate_bar_s":       build_rate,
        "compressor_load":                 np.clip(compressor_load, 0.0, 1.0),
        "brake_demand":                    np.clip(brake_demand, 0.0, 1.0),
        "leakage_rate_bar_s":              leakage_rate,
        "valve_response_delay_s":          valve_delay_s,
        "pressure_fluctuation":            fluctuation,
        "pressure_diff_bar":               pressure_diff,
        "vehicle_speed_m_s":               v_x,
        "steering_angle_deg":              np.degrees(delta),
        "yaw_rate_deg_s":                  yaw_rate_deg_s,
        "lateral_acc_m_s2":                lat_acc_m_s2,
        "longitudinal_acc_m_s2":           long_acc_m_s2,
        "suspension_deflection_front_mm":  defl_front_mm,
        "suspension_deflection_rear_mm":   defl_rear_mm,
    })
    return df


# ===========================================================================
# Fault Injection
# ===========================================================================

def _make_intermittent_mask(n_fault: int, rng: np.random.Generator) -> np.ndarray:
    """
    Return a [0, 1] amplitude factor array for intermittent fault behaviour.

    1-2 random recovery windows (duration 12-45 steps) where the fault signal
    attenuates to near-zero, simulating intermittent component failures.
    """
    mask = np.ones(n_fault, dtype=float)
    n_windows = int(rng.integers(1, 3))
    for _ in range(n_windows):
        dur   = int(rng.integers(12, 46))
        start = int(rng.integers(0, max(1, n_fault - dur)))
        attn  = float(rng.uniform(0.0, 0.20))
        mask[start:start + dur] = attn
    return mask


def inject_fault(
    df: pd.DataFrame,
    label: str,
    cfg: SequenceConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Inject a fault pattern into a baseline normal APS + dynamics sequence.

    Design goal: SNR ~2-3x background noise, faults buried in elevated and
    non-stationary noise. Target ~75-85% F1-macro for sequence classifiers.

    Difficulty levers vs. the previous version:
      - Fault magnitudes reduced ~40-50% across all five types.
      - Fault onset pushed later (25-62% through sequence).
      - 40% of fault sequences are intermittent (random recovery windows).
      - Normal sequences contain confounding patterns (compressor hiccups,
        secondary drifts, fluctuation bursts) to increase inter-class confusion.
      - Non-stationary noise envelope in normal simulation.

    Each fault has cross-subsystem coupling to vehicle dynamics signals:

    leakage_fault
        Continuous pressure drop (0.003-0.0056 bar/s) in both circuits,
        uncorrelated with braking. Small compressor bump, noisy. Reduced
        available brake pressure -> a_x less negative at brake events.

    compressor_fault
        Subtle compressor decay to 0.65-0.77 (close to normal range). Slow
        post-brake pressure recovery (deficit factor 6.0). Delayed a_x onset.

    valve_delay_fault
        Episodic pressure_diff + fluctuation spikes during brake events only.
        Asymmetric circuit response -> yaw disturbance during braking.

    fluctuation_fault
        Growing multi-frequency oscillation (3.5/7/12 Hz). Pressure pulsations
        couple into suspension through pneumatic actuators -> suspension
        deflection amplitude grows.

    circuit_imbalance_fault
        Secondary circuit drifts down 0.4-0.7 bar. Left/right braking
        imbalance -> yaw buildup proportional to brake demand.
    """
    out = df.copy()
    dt  = 1.0 / cfg.sample_rate_hz
    n   = len(out)

    # Later onset: less observation window, harder to classify
    fault_start_idx = int(rng.integers(int(n * 0.25), int(n * 0.62)))
    n_fault  = n - fault_start_idx
    fault_t  = np.arange(n_fault) * dt
    fault_mask = np.zeros(n, dtype=int)
    fault_mask[fault_start_idx:] = 1

    if label == "normal":
        out["fault_active"] = 0
        out["label"]        = label
        return out

    # Wider strength range with lower ceiling -> more overlap with normal background
    strength = float(rng.uniform(0.20, 0.65))

    # Intermittent fault: 40% of sequences get random recovery windows
    if rng.random() < 0.40 and n_fault > 80:
        ifactor = _make_intermittent_mask(n_fault, rng)
    else:
        ifactor = np.ones(n_fault)

    p1     = out["air_pressure_primary_bar"].to_numpy().copy()
    p2     = out["air_pressure_secondary_bar"].to_numpy().copy()
    comp   = out["compressor_load"].to_numpy().copy()
    brake  = out["brake_demand"].to_numpy()
    fluct  = out["pressure_fluctuation"].to_numpy().copy()
    v_x    = out["vehicle_speed_m_s"].to_numpy().copy()
    yaw    = out["yaw_rate_deg_s"].to_numpy().copy()
    ax     = out["longitudinal_acc_m_s2"].to_numpy().copy()
    defl_f = out["suspension_deflection_front_mm"].to_numpy().copy()
    defl_r = out["suspension_deflection_rear_mm"].to_numpy().copy()

    if label == "leakage_fault":
        # --- APS: continuous exponential-ramp leak, both circuits ---
        # Reduced magnitude: max ~0.0056 bar/s (was 0.014); buried in larger noise
        tau        = 1.5 + (1.0 - strength) * 3.5
        leak_ramp  = (1.0 - np.exp(-fault_t / tau)) * ifactor
        leak_rate  = (0.003 + 0.004 * strength) * leak_ramp   # 0.003-0.0056 bar/s
        leak_noise = rng.normal(0.0, 0.0020, n_fault)
        p1[fault_start_idx:] -= np.cumsum(leak_rate + np.abs(leak_noise)) * dt
        p2[fault_start_idx:] -= np.cumsum(leak_rate * 0.97 + np.abs(leak_noise * 0.85)) * dt

        # Compressor bump is small and noisy - hard to distinguish from hiccups
        comp_bump = 0.025 * leak_ramp + rng.normal(0.0, 0.018, n_fault)
        comp[fault_start_idx:] = np.clip(comp[fault_start_idx:] + comp_bump, 0.0, 1.0)

        # --- Vehicle dynamics: reduced brake force -> a_x less negative ---
        pressure_deficit = np.zeros(n)
        pressure_deficit[fault_start_idx:] = (
            np.cumsum(leak_rate) * dt / cfg.target_pressure_bar
        )
        pressure_deficit = np.clip(pressure_deficit, 0.0, 0.4)
        ax_reduction = pressure_deficit * brake * 0.9
        ax[fault_start_idx:] += ax_reduction[fault_start_idx:]

    elif label == "compressor_fault":
        # --- APS: subtle compressor decay; slow post-brake recovery ---
        # Decay target 0.65-0.77 (was 0.55-0.70), much closer to normal operating range
        decay_end = 0.65 + 0.12 * (1.0 - strength)
        deviation = np.linspace(0.0, 1.0 - decay_end, n_fault)  # deviation from 1.0
        deviation = deviation * ifactor + rng.normal(0.0, 0.018, n_fault)
        decay     = np.clip(1.0 - deviation, decay_end - 0.05, 1.0)
        comp[fault_start_idx:] = np.clip(comp[fault_start_idx:] * decay, 0.0, 1.0)

        brake_end = np.zeros(n)
        if n_fault > 1:
            diff = np.diff(brake[fault_start_idx:], prepend=brake[fault_start_idx])
            brake_end[fault_start_idx:] = np.clip(-diff, 0.0, None)

        full_decay       = np.concatenate([np.ones(fault_start_idx), decay])
        deficit_signal   = brake_end * (1.0 - full_decay) * 0.50
        # Reduced recovery factor: 6.0 (was 12.0) -> weaker pressure deficit
        recovery_deficit = np.cumsum(deficit_signal) * dt * 6.0
        recovery_noise   = rng.normal(0.0, 0.022, n) * (recovery_deficit > 0.003)
        p1 -= recovery_deficit + recovery_noise
        p2 -= recovery_deficit * 0.82 + recovery_noise * 0.75

        # --- Vehicle dynamics: delayed braking response -> shifted a_x ---
        delay_brake = apply_delay(brake, int(0.2 / dt))
        ax_deficit  = (delay_brake - brake) * 2.0 * (1.0 - full_decay)
        ax[fault_start_idx:] += ax_deficit[fault_start_idx:] * 0.3

    elif label == "valve_delay_fault":
        # --- APS: episodic mismatch spikes at brake events ---
        # Reduced peak: 0.06-0.10 bar (was 0.12-0.18); harder to detect over noise
        delay_steps = max(2, int(rng.uniform(0.04, 0.15) * strength / dt))
        delayed_p1  = apply_delay(brake, delay_steps)
        delayed_p2  = apply_delay(brake, delay_steps * 2)

        fi_idx = fault_start_idx
        for i in range(fi_idx, n):
            ifac = float(ifactor[i - fi_idx])
            m1 = brake[i] - delayed_p1[i]
            m2 = brake[i] - delayed_p2[i]
            p1[i]    += ifac * (0.06 + 0.04 * strength) * m1 + rng.normal(0.0, 0.012)
            p2[i]    -= ifac * (0.05 + 0.03 * strength) * m2 + rng.normal(0.0, 0.012)
            fluct[i] += ifac * abs(m1 - m2) * (0.14 + 0.06 * strength)

            # --- Vehicle dynamics: asymmetric valve -> yaw disturbance ---
            yaw[i] += ifac * (m1 - m2) * strength * 1.8 + rng.normal(0.0, 0.06)

    elif label == "fluctuation_fault":
        # --- APS: growing multi-frequency oscillation ---
        # Reduced peak: 0.020-0.050 bar (was 0.050-0.100); barely above noise floor
        amp_ramp = np.linspace(0.0, 0.020 + 0.030 * strength, n_fault) * ifactor
        osc = (
              amp_ramp * np.sin(2 * np.pi * 3.5  * fault_t)
            + 0.50 * amp_ramp * np.sin(2 * np.pi * 7.0  * fault_t)
            + 0.28 * amp_ramp * np.sin(2 * np.pi * 12.0 * fault_t)
        )
        noise = rng.normal(0.0, amp_ramp * 0.10 + 0.012)
        p1[fault_start_idx:] += osc + noise
        p2[fault_start_idx:] += 0.78 * osc + 0.78 * noise
        fluct[fault_start_idx:] += np.abs(osc + noise) + amp_ramp * 0.025

        # --- Vehicle dynamics: pressure pulsations excite suspension ---
        susp_excitation = amp_ramp * np.sin(2 * np.pi * 3.5 * fault_t) * 1.5
        defl_f[fault_start_idx:] += susp_excitation * strength * (
            0.8 + rng.normal(0.0, 0.12, n_fault)
        )
        defl_r[fault_start_idx:] += susp_excitation * strength * 0.55

    elif label == "circuit_imbalance_fault":
        # --- APS: secondary circuit drifts down ---
        # Reduced imbalance: 0.18-0.33 bar max (was 0.40-0.63); close to normal bias
        max_imb   = 0.18 + 0.15 * strength
        imbalance = np.linspace(0.0, max_imb, n_fault) * ifactor
        imb_noise = np.cumsum(rng.normal(0.0, 0.005, n_fault)) * dt * 6.0
        p2[fault_start_idx:] -= imbalance + np.clip(imb_noise, -0.08, 0.08)

        # --- Vehicle dynamics: left/right braking imbalance -> yaw buildup ---
        yaw_buildup = np.linspace(0.0, 0.9 * strength, n_fault) * ifactor
        yaw[fault_start_idx:] += (
            yaw_buildup * brake[fault_start_idx:] * 2.5
            + rng.normal(0.0, 0.10, n_fault)
        )

    else:
        raise ValueError(f"Unsupported label: {label}")

    p1 = np.clip(p1, 2.5, 11.5)
    p2 = np.clip(p2, 2.5, 11.5)

    out["air_pressure_primary_bar"]        = p1
    out["air_pressure_secondary_bar"]      = p2
    out["pressure_build_rate_bar_s"]       = np.gradient(p1, dt)
    out["compressor_load"]                 = np.clip(comp, 0.0, 1.0)
    out["pressure_fluctuation"]            = np.clip(fluct, 0.0, None)
    out["pressure_diff_bar"]               = np.abs(p1 - p2)
    out["longitudinal_acc_m_s2"]           = ax
    out["yaw_rate_deg_s"]                  = yaw
    out["suspension_deflection_front_mm"]  = defl_f
    out["suspension_deflection_rear_mm"]   = defl_r
    out["fault_active"]                    = fault_mask
    out["label"]                           = label
    return out


# ===========================================================================
# Sequence Generation Pipeline
# ===========================================================================

def generate_one_sequence(
    sequence_id: int,
    label: str,
    cfg: SequenceConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate a single labeled sequence and prepend sequence_id."""
    base = simulate_normal_sequence(cfg, rng)
    seq  = inject_fault(base, label, cfg, rng)
    seq.insert(0, "sequence_id", sequence_id)
    return seq


def build_label_plan(
    num_sequences: int,
    labels: List[str],
    balanced: bool = True,
) -> List[str]:
    """
    Build a label assignment plan.

    balanced=True produces an equal number of each label (suitable for
    baseline experiments); set balanced=False for a long-tail distribution.
    """
    if not balanced:
        return [random.choice(labels) for _ in range(num_sequences)]
    plan: List[str] = []
    base = num_sequences // len(labels)
    rem  = num_sequences % len(labels)
    for i, lab in enumerate(labels):
        plan.extend([lab] * (base + (1 if i < rem else 0)))
    random.shuffle(plan)
    return plan


def summarize_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Per-sequence window-level statistics for all observable columns."""
    grouped = df.groupby("sequence_id")
    summary = grouped.agg(
        label=("label", "first"),
        # APS statistics
        p1_mean          =("air_pressure_primary_bar",   "mean"),
        p1_std           =("air_pressure_primary_bar",   "std"),
        p1_min           =("air_pressure_primary_bar",   "min"),
        p2_mean          =("air_pressure_secondary_bar", "mean"),
        build_rate_mean  =("pressure_build_rate_bar_s",  "mean"),
        build_rate_max   =("pressure_build_rate_bar_s",  "max"),
        brake_demand_mean=("brake_demand",               "mean"),
        leakage_mean     =("leakage_rate_bar_s",         "mean"),
        delay_mean       =("valve_response_delay_s",     "mean"),
        fluctuation_mean =("pressure_fluctuation",       "mean"),
        diff_mean        =("pressure_diff_bar",          "mean"),
        fault_ratio      =("fault_active",               "mean"),
        # Vehicle dynamics statistics
        speed_mean      =("vehicle_speed_m_s",               "mean"),
        yaw_std         =("yaw_rate_deg_s",                  "std"),
        lat_acc_max     =("lateral_acc_m_s2",                lambda x: x.abs().max()),
        long_acc_min    =("longitudinal_acc_m_s2",           "min"),
        defl_f_std      =("suspension_deflection_front_mm",  "std"),
        defl_r_std      =("suspension_deflection_rear_mm",   "std"),
    ).reset_index()
    return summary


# ===========================================================================
# Latent / leakage columns (hidden from model input by default)
# ===========================================================================

# leakage_rate_bar_s    : directly encodes leak fault parameter (unobservable)
# valve_response_delay_s: directly encodes valve delay parameter (unobservable)
# fault_active          : marks fault onset time (severe label leakage if kept)
_LATENT_COLS    = ["leakage_rate_bar_s", "valve_response_delay_s"]
_LABEL_LEAK_COLS = ["fault_active"]

_DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset", "scania_aps_timeseries_long.csv"
)
_DEFAULT_SUMMARY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset", "scania_aps_timeseries_summary.csv"
)


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Scania APS time-series simulation data"
    )
    parser.add_argument("--num_sequences",      type=int,   default=3000,
                        help="Number of sequences to generate (default: 3000)")
    parser.add_argument("--seq_len",            type=int,   default=500,
                        help="Time steps per sequence")
    parser.add_argument("--sample_rate_hz",     type=float, default=50.0,
                        help="Sampling frequency [Hz]")
    parser.add_argument("--seed",               type=int,   default=42,
                        help="Global random seed")
    parser.add_argument("--output_csv",         type=str,   default=_DEFAULT_OUTPUT,
                        help="Long-form CSV output path")
    parser.add_argument("--output_summary_csv", type=str,   default=_DEFAULT_SUMMARY,
                        help="Window-level summary CSV output path")
    parser.add_argument("--imbalanced",         action="store_true",
                        help="If set, skip class-balanced sampling")
    parser.add_argument("--include_latent",     action="store_true",
                        help="Keep latent columns (leakage_rate_bar_s / "
                             "valve_response_delay_s / fault_active). "
                             "For analysis only; must be removed for training.")
    args = parser.parse_args()

    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = SequenceConfig(
        seq_len=args.seq_len,
        sample_rate_hz=args.sample_rate_hz,
        seed=args.seed,
    )

    label_plan = build_label_plan(
        num_sequences=args.num_sequences,
        labels=DEFAULT_LABELS,
        balanced=not args.imbalanced,
    )

    all_sequences: List[pd.DataFrame] = []
    for sequence_id, label in enumerate(label_plan):
        seq_df = generate_one_sequence(sequence_id, label, cfg, rng)
        all_sequences.append(seq_df)

    long_df = pd.concat(all_sequences, ignore_index=True)

    # Drop latent and label-leakage columns by default
    if not args.include_latent:
        drop_cols = [c for c in _LATENT_COLS + _LABEL_LEAK_COLS if c in long_df.columns]
        long_df = long_df.drop(columns=drop_cols)

    summary_df = summarize_sequences(pd.concat(all_sequences, ignore_index=True))

    # Fix: os.path.dirname on a bare filename returns "", use abspath first
    out_dir = os.path.dirname(os.path.abspath(args.output_csv))
    sum_dir = os.path.dirname(os.path.abspath(args.output_summary_csv))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(sum_dir, exist_ok=True)

    long_df.to_csv(args.output_csv, index=False)
    summary_df.to_csv(args.output_summary_csv, index=False)

    print("Data generation complete.")
    print(f"Long-form output : {args.output_csv}  shape={long_df.shape}")
    print(f"Summary output   : {args.output_summary_csv}")
    if not args.include_latent:
        print(f"[Latent columns removed] {_LATENT_COLS + _LABEL_LEAK_COLS}")
    print("Class counts:")
    print(summary_df["label"].value_counts())


if __name__ == "__main__":
    main()
