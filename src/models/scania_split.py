from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ScaniaVidSplit:
    train: set[int]
    selection_val: set[int]
    survival_test: set[int]


def split_scania_vids(
    df_tte: pd.DataFrame,
    seed: int = 42,
    selection_val_ratio: float = 0.15,
    survival_test_ratio: float = 0.15,
) -> ScaniaVidSplit:
    holdout_ratio = selection_val_ratio + survival_test_ratio
    if not 0.0 < holdout_ratio < 1.0:
        raise ValueError("selection_val_ratio + survival_test_ratio must be between 0 and 1")

    labels = (
        df_tte[["vehicle_id", "in_study_repair"]]
        .drop_duplicates("vehicle_id")
        .sort_values("vehicle_id")
    )
    vids = labels["vehicle_id"].astype(int).to_numpy()
    events = labels["in_study_repair"].astype(int).to_numpy()

    train_vids, holdout_vids, _, holdout_events = train_test_split(
        vids,
        events,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=events,
    )
    test_fraction_of_holdout = survival_test_ratio / holdout_ratio
    selection_vids, test_vids = train_test_split(
        holdout_vids,
        test_size=test_fraction_of_holdout,
        random_state=seed + 1,
        stratify=holdout_events,
    )
    return ScaniaVidSplit(
        train=set(map(int, train_vids)),
        selection_val=set(map(int, selection_vids)),
        survival_test=set(map(int, test_vids)),
    )


def filter_vids(df: pd.DataFrame, vids: set[int]) -> pd.DataFrame:
    return df[df["vehicle_id"].astype(int).isin(vids)].copy()
