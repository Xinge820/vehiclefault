"""Rebuild the common vehicle-level holdout of the Scania checkpoints."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _read_data(project):
    project = Path(project)
    data = project / "datasets" / "scania" if (project / "datasets").is_dir() else project / "dataset" / "scania"
    labels = pd.read_csv(data / "train_tte.csv", index_col="vehicle_id").rename(
        columns={"length_of_study_time_step": "time", "in_study_repair": "event"}
    )
    if not labels.index.is_unique:
        raise ValueError("Duplicate Scania survival labels")
    readouts = pd.read_csv(data / "train_operational_readouts.csv", usecols=["vehicle_id", "time_step"])
    return labels[["time", "event"]], readouts


def _validation_ids(ordered, proposed_seed, baseline_seeds):
    # The original main trainer used sorted IDs; the baseline trainers iterated a set.
    _, main_validation = train_test_split(ordered, test_size=0.2, random_state=proposed_seed)
    shared = set(main_validation)
    baseline_order = list(set(ordered))
    folds = {}
    for seed in sorted(set(baseline_seeds)):
        _, validation = train_test_split(baseline_order, test_size=0.2, random_state=seed)
        folds[seed] = sorted(validation)
        shared.intersection_update(validation)
    return sorted(shared), folds


def _validate(cohort):
    if cohort.empty or not cohort["event"].isin([0, 1]).all() or not np.isfinite(cohort).all().all():
        raise ValueError("Invalid shared Scania validation cohort")


def load_cohort(project, *, proposed_seed=42, baseline_seeds=(42, 1, 2)):
    """Return absolute follow-up time, event indicator and last readout per shared validation vehicle."""
    labels, readouts = _read_data(project)
    last = readouts.groupby("vehicle_id")["time_step"].max().rename("last")
    vehicles = labels.join(last, how="inner").sort_index()
    shared, _ = _validation_ids(vehicles.index.to_list(), proposed_seed, baseline_seeds)
    cohort = vehicles.loc[shared].copy()
    _validate(cohort)
    cohort["time"] = cohort["time"].clip(lower=1e-5).astype("float32")
    cohort["last"] = cohort["last"].astype("float32")
    return cohort


def load_random_cohort(project, *, proposed_seed=42, baseline_seeds=(42, 1, 2), snapshot_seed=42):
    """Select one archived validation snapshot per shared held-out vehicle."""
    labels, readouts = _read_data(project)
    counts = readouts.groupby("vehicle_id").size()
    ordered = labels.index.intersection(counts.index).sort_values().to_list()
    shared, folds = _validation_ids(ordered, proposed_seed, (*baseline_seeds, snapshot_seed))
    fold = folds[snapshot_seed]

    # Replay the whole validation stream from 快照.py before subsetting by checkpoint.
    rng = np.random.RandomState(snapshot_seed + 1)
    indices = [rng.randint(count) for count in counts.loc[fold]]
    cohort = labels.loc[shared].copy()
    cohort["idx"] = pd.Series(indices, index=fold, dtype="int64").loc[shared]
    readings = readouts[readouts["vehicle_id"].isin(shared)].sort_values(["vehicle_id", "time_step"])
    ordinal = readings.groupby("vehicle_id").cumcount()
    chosen = readings.loc[ordinal == readings["vehicle_id"].map(cohort["idx"])]
    cohort["last"] = chosen.set_index("vehicle_id")["time_step"]
    _validate(cohort)
    events = cohort[cohort["event"] == 1]
    if events.empty or (events["time"] < events["last"]).any():
        raise ValueError("No usable failure follow-up at the shared Scania snapshots")
    return cohort
