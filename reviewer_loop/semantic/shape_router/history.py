"""Compute Scania shape covariates before fitting any training-only statistics."""
from dataclasses import dataclass
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Use the same package root as scania_revision/scania.py. Importing the
# outer src namespace first would shadow the project's src/src symlink.
SOURCE = str(Path(__file__).resolve().parents[3] / 'src')
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)
from src.data.preprocess_scania4class import HIST_GROUPS, COUNTER_COLS


def _directness(x):
    steps = np.linalg.norm(np.diff(x, axis=1), axis=-1)
    net = np.linalg.norm(x[:, -1] - x[:, 0], axis=-1)
    path = steps.sum(1)
    return net / np.where(path > 0, path, np.nan), path


def _aggregate(values, minimum, reducer):
    stacked = np.stack(values, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        result = reducer(stacked, axis=1)
    result[np.isfinite(stacked).sum(1) < minimum] = np.nan
    return result


def summarize(raw, positions):
    """Five chronological row indices per sample. Negative indices denote missing rows.

    Columns are histogram directness, path, rate directness, relative rate
    variation, reversal fraction, time span and gap coefficient of variation.
    The caller must select the history or follow-up interval before this step.
    """
    valid = (positions >= 0).all(1)
    result = np.full((len(positions), 7), np.nan)
    if not valid.any():
        return result
    p = positions[valid]
    ids = raw.vehicle_id.to_numpy()[p]
    times = raw.time_step.to_numpy()[p]
    # Scania dates have 0.2-unit resolution.
    ticks = np.rint(times * 5)
    gaps = np.diff(ticks, axis=1) / 5
    if p.shape[1] != 5 or (ids != ids[:, :1]).any() or not (gaps > 0).all():
        raise ValueError("Expected five ordered readings from the same vehicle")
    if not np.allclose(times * 5, ticks, atol=1e-7, rtol=0):
        raise ValueError("Expected Scania time steps on the 0.2 grid")
    hist = []
    for cols in HIST_GROUPS.values():
        delta = np.diff(raw[cols].to_numpy(float)[p], axis=1)
        good = np.isfinite(delta).all((1, 2)) & (delta >= 0).all((1, 2))
        good &= (delta.sum(2) > 0).all(1)
        d = delta[good]
        h = np.full((len(p), 2), np.nan)
        h[good] = np.column_stack(_directness(np.sqrt(d / d.sum(2, keepdims=True) / 2)))
        hist.append(h)
    rates = np.diff(raw[COUNTER_COLS].to_numpy(float)[p], axis=1) / gaps[:, :, None]
    counters = []
    for j in range(len(COUNTER_COLS)):
        v = rates[:, :, j]
        good = np.isfinite(v).all(1) & (v >= 0).all(1) & (v.sum(1) > 0)
        eff, path = _directness(v[:, :, None])
        denom = (v[:, 1:] + v[:, :-1]).sum(1)
        change = np.diff(v, axis=1)
        turn = (change[:, 1:] * change[:, :-1] < 0).mean(1)
        turn[~np.isfinite(eff)] = np.nan
        c = np.c_[eff, path / np.where(denom > 0, denom, np.nan), turn]
        c[~good] = np.nan
        counters.append(c)
    result[valid] = np.c_[
        _aggregate(hist, 3, np.nanmean), _aggregate(counters, 4, np.nanmedian),
        gaps.sum(1), gaps.std(1) / gaps.mean(1)
    ]
    return result


@dataclass
class History:
    ids: np.ndarray
    age: np.ndarray
    valid: np.ndarray
    base: np.ndarray
    shape: np.ndarray


def history(readouts, ids, age):
    """One prediction per vehicle per call. Return rows in the supplied roster order."""
    ids = np.asarray(ids)
    age = np.asarray(age, dtype=float)
    if ids.ndim != 1 or age.shape != ids.shape or not len(ids):
        raise ValueError("Supply equally sized, nonempty ID and age vectors")
    if pd.isna(ids).any() or not pd.Index(ids).is_unique or not np.isfinite(age).all():
        raise ValueError("Require distinct vehicle IDs and finite ages")
    cutoff = pd.Series(age, index=ids)
    raw = readouts.loc[readouts.time_step <= readouts.vehicle_id.map(cutoff)]
    raw = raw.sort_values(['vehicle_id', 'time_step']).reset_index(drop=True)
    if raw.duplicated(['vehicle_id', 'time_step']).any():
        raise ValueError("Duplicate reading time within a vehicle")
    groups = raw.groupby('vehicle_id')
    lengths = groups.size().reindex(ids, fill_value=0).to_numpy()
    if (lengths < 4).any():
        raise ValueError("Each inspection needs at least four past readings")
    last = groups.tail(1).reset_index().set_index('vehicle_id').loc[ids]
    pos = last['index'].to_numpy()[:, None] + np.arange(-16, 1)
    pos[17 - np.arange(17) > lengths[:, None]] = -1
    # Seven overlapping windows, newest first. No difference crosses the cutoff.
    windows = [summarize(raw, pos[:, k:k+5]) for k in range(12, -1, -2)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(np.stack(windows, axis=1), axis=1)
    ok = np.isfinite(mean[:, :4]).all(1)
    base = np.c_[np.log(.01 + mean[:, 1]), np.log(.01 + mean[:, 3]),
                 np.log1p(lengths.clip(max=32)), np.log1p(age - last.time_step.to_numpy()),
                 np.log1p(mean[:, 5]), mean[:, 6]]
    return History(ids.copy(), age.copy(), ok, np.nan_to_num(base),
                   np.nan_to_num(mean[:, [0, 2, 4]]))


def _design(b):
    return np.c_[b, b*b, b[:, 0] * b[:, 1]]


class ShapeTeacher:
    """Fit once on training histories, then reuse at every inspection."""
    def _scores(self, data):
        b = self.base.transform(data.base).clip(-3, 3)
        h = _design(b)
        s = self.scale.transform(data.shape - self.res.predict(h)).clip(-3, 3)
        score = (s[:, 0] + s[:, 1] - .5 * s[:, 2]) / 2.5
        return b, h, score

    def fit(self, data):
        ok = data.valid
        if ok.sum() < 2:
            raise ValueError("Insufficient usable training histories")
        self.base = StandardScaler().fit(data.base[ok])
        b = self.base.transform(data.base).clip(-3, 3)
        amp = b[:, :2].mean(1)
        self.cut = np.quantile(amp[ok], .40)
        active = ok & (amp >= self.cut)
        h = _design(b)
        self.res = Ridge(15.).fit(h[ok], data.shape[ok])
        self.scale = StandardScaler().fit((data.shape - self.res.predict(h))[ok])
        self.parts_mean = ((data.shape[ok] - self.res.intercept_) / self.scale.scale_).mean(0)
        _, _, score = self._scores(data)
        self.rule = Ridge(15.).fit(h[active], score[active])
        diff = (score - self.rule.predict(h))[active]
        self.center, self.spread = np.median(diff), np.std(diff)
        if self.spread < 1e-10:
            raise ValueError("No variation in the active training trajectories")
        return self

    def transform(self, data, mode='parts'):
        """Return query context and auxiliary targets. Neither uses future outcomes."""
        b, h, score = self._scores(data)
        activity = b[:, :2].mean(1) - self.cut
        direct = ((score - self.rule.predict(h) - self.center) / self.spread).clip(-3, 3)
        target = np.where(data.valid & (activity >= 0), np.where(direct >= 0, 1, 2), 0)
        if mode == 'parts':
            raw = (data.shape - self.res.intercept_) / self.scale.scale_
            ctx = np.c_[b, (raw - self.parts_mean).clip(-3, 3), ~data.valid]
        elif mode == 'score':
            ctx = np.c_[activity, direct, ~data.valid]
        else:
            raise ValueError("Choose parts or score")
        ctx[~data.valid, :-1] = 0.
        return ctx.astype(np.float32), target.astype(np.int64)
