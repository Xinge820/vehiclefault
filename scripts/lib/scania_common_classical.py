"""Predict residual survival from the four Scania snapshot checkpoints at the last reading."""
import importlib.util
from functools import lru_cache
from pathlib import Path
import sys

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

SNAPSHOT = Path(__file__).resolve().parents[2] / "src/evaluation/baseline/scania/classical/snapshot"


@lru_cache(maxsize=1)
def _replay_module():
    sys.path.insert(0, str(SNAPSHOT))
    spec = importlib.util.spec_from_file_location("scania_snapshot_replay", SNAPSHOT / "复测.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    return replay


def _calibrated_survival(replay, name, model, train, features, delays, n_held_out, seed):
    if name == "CPH":
        scaler, cox = model["scaler"], model["model"]
        np.testing.assert_allclose(train["x"].mean(0, dtype="d"), scaler.mean_, atol=1e-12)
        curves = cox.predict_survival_function(scaler.transform(features))
        survival = np.ones_like(delays)
        for row, fn in enumerate(curves):
            observed = (delays[row] >= fn.x[0]) & (delays[row] > 0)
            survival[row, observed] = fn(np.minimum(delays[row, observed], fn.x[-1]))
        return survival

    if model.random_state != seed:
        raise ValueError(f"{name}: seed mismatch ({model.random_state}, {seed})")
    predict = model.predict_risk
    if name == "RSF":
        def predict(x):
            return replay.rsf_endpoint(model, x)

    # Preserve the training-row tie order used by the archived baseline hazard.
    torch.manual_seed(seed)
    next(iter(DataLoader(range(n_held_out), batch_size=2048)))
    perm = np.concatenate(list(DataLoader(range(len(train["vid"])), batch_size=2048, shuffle=True)))
    time, event = train["t"][perm], train["e"][perm]
    raw = predict(train["x"][perm])
    train_risk, _ = replay.cindex(raw, time, event)
    risk = predict(features)
    if not np.array_equal(train_risk, raw):
        np.testing.assert_array_equal(train_risk, -raw)
        risk = -risk

    survival = np.empty_like(delays)
    for start in range(0, len(features), 32):
        chunk = slice(start, start + 32)
        query, index = np.unique(delays[chunk], return_inverse=True)
        s = replay.baseline_curve(time, event, train_risk, risk[chunk], query)
        survival[chunk] = np.take_along_axis(s, index.reshape(delays[chunk].shape), axis=1)
    return survival


def predict(entry, ids, cache, grid):
    """Return vehicle ID -> (formula-A absolute mean, absolute survival on grid[1:])."""
    replay = _replay_module()
    seed = int(entry["seed"])
    cache = Path(cache)
    files = [cache / f"{seed}_{fold}.npz" for fold in ("train", "val")]
    if not all(path.exists() for path in files):
        replay.snapshots(cache)
    ids = list(map(int, ids))
    grid = np.asarray(grid, dtype=float)
    with np.load(files[0]) as train, np.load(files[1]) as val:
        if set(ids).intersection(train["vid"]):
            raise ValueError(f"{entry['model']}: evaluation vehicle occurs in training split")
        position = {int(vid): i for i, vid in enumerate(val["vid"])}
        ix = [position[vid] for vid in ids]
        delays = np.maximum(0.0, grid[None, 1:] - val["last"][ix, None])
        name = entry["model"]
        # The archived forest has many arrays. Memory mapping holds a descriptor per array.
        model = joblib.load(entry["path"])
        survival = _calibrated_survival(replay, name, model, train, val["xlast"][ix],
                                        delays, len(position), seed)
    survival[delays == 0] = 1.0
    if (not np.isfinite(survival).all() or np.any((survival < 0) | (survival > 1))
            or np.any(np.diff(survival, axis=1) > 1e-10)):
        raise ValueError(f"{name}: invalid survival probabilities")
    mass = -np.diff(np.column_stack((np.ones(len(ids)), survival)), axis=1)
    total = mass.sum(axis=1)
    lifetime = np.full(len(ids), np.nan)
    np.divide(mass @ ((grid[1:] + grid[:-1]) / 2), total, out=lifetime, where=total > 0)
    return {vid: (float(lifetime[i]), survival[i]) for i, vid in enumerate(ids)}


def random_rul(entries, project, archive, cohort, tmp):
    """Predict mean residual life at the common seed42 random validation landmarks."""
    replay = _replay_module()
    import 快照 as snapshots

    cache = Path(tmp)
    entries = list(entries)
    seeds = {42, *(int(entry["seed"]) for entry in entries)}
    if not all((cache / f"{seed}_{fold}.npz").is_file()
               for seed in seeds for fold in ("train", "val")):
        snapshots.ROOT = Path(project)
        snapshots.snapshots(cache)
    if not cohort.index.is_unique or not cohort.index.is_monotonic_increasing:
        raise ValueError("Expected one random landmark per vehicle in sorted order")
    ids = cohort.index.to_numpy(dtype=int)
    with np.load(cache / "42_val.npz") as reference:
        positions = {int(vid): i for i, vid in enumerate(reference["vid"])}
        ix = [positions[vid] for vid in ids]
        features = reference["x"][ix]
        np.testing.assert_allclose(features[:, 0], np.log1p(cohort["last"]), atol=1e-6)
        np.testing.assert_array_equal(reference["e"][ix], cohort["event"])
        # At the first reading a prefix-only rolling standard deviation has no second row to bfill from.
        counters = len(snapshots.prep.COUNTER_COLS)
        features[cohort["idx"].to_numpy() == 0, -2*counters:-counters] = 0
    # One residual-time integration grid from training data for all four survival models.
    with np.load(cache / "42_train.npz") as training_reference:
        grid = np.linspace(0, float(training_reference["t"].max()), 100)
    delays = np.broadcast_to(grid, (len(ids), len(grid)))
    predictions = {}
    for entry in entries:
        seed, name = int(entry["seed"]), entry["model"]
        with np.load(cache / f"{seed}_train.npz") as train, np.load(cache / f"{seed}_val.npz") as val:
            held_out = val["vid"]
            if np.intersect1d(ids, train["vid"]).size or not np.isin(ids, held_out).all():
                raise ValueError(f"{name}: random landmark vehicle outside its validation split")
            model = joblib.load(entry["path"])
            survival = _calibrated_survival(replay, name, model, train, features, delays, len(held_out), seed)
            del model
        if (not np.isfinite(survival).all() or np.any((survival < 0) | (survival > 1))
                or np.any(np.diff(survival, axis=1) > 1e-10)):
            raise ValueError(f"{name}: invalid random-landmark survival probabilities")
        predictions[name] = np.trapz(survival, grid, axis=1)
    return predictions
