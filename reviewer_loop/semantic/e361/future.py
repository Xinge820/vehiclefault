"""Read later measurements only after the model and its routes are frozen."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shape_router" / "landmark"))
from follow13 import CSV, COLS, select, summarize


def observations(data):
    ids = data["id"]
    cut = np.rint(5 * data["age"]).astype(int)
    stop = np.rint(5 * (data["age"] + data["u"])).astype(int)
    frames = pd.read_csv(CSV, usecols=COLS, chunksize=50000)
    raw = pd.concat([c[c.vehicle_id.isin(ids) & (c.time_step <= data["age"].max() + 60)]
                     for c in frames], ignore_index=True)
    raw = raw.sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)
    vehicles = raw.vehicle_id.to_numpy()
    assert len(ids) == len(set(ids)) and set(vehicles) == set(ids)
    ticks = np.rint(5 * raw.time_step.to_numpy()).astype(int)
    pos = np.full((len(ids), 2, 5), -1, dtype=int)
    for i, (a, b) in enumerate(zip(vehicles.searchsorted(ids), vehicles.searchsorted(ids, "right"))):
        chosen = select(ticks[a:b], cut[i], stop[i])
        valid = chosen >= 0
        future = ticks[a:b][chosen[valid]]
        assert ((future > cut[i]) & (future < stop[i]) & (future <= cut[i] + 300)).all()
        pos[i][valid] = a + chosen[valid]
    return {key: summarize(raw, pos[:, j]) for j, key in enumerate(("early", "grid"))}


def evaluate(data, teacher, routes):
    n = len(teacher)
    rng = np.random.default_rng(361)
    # A vehicle receives one multiplicity shared by all seeds, groups and endpoints.
    w = np.vstack((np.ones(n), rng.multinomial(n, np.ones(n) / n, size=1000)))
    rows, pairs = [], []
    for view, values in observations(data).items():
        for target, j in (("path", 1), ("direct", 0), ("reverse", 4)):
            y = values[:, j]
            ok = np.isfinite(y)
            for label, groups in (("T", np.broadcast_to(teacher, routes.shape)), ("E", routes)):
                boot = []
                for c in range(3):
                    counts = (groups == c).sum(0)
                    den = w @ (ok * counts)
                    assert den.min() > 0
                    vals = (w @ (np.nan_to_num(y) * counts)) / den
                    boot.append(vals)
                    rows.append(dict(view=view, target=target, group=label+str(c), mean=vals[0],
                                     coverage=den[0]/counts.sum(), cars=int((ok & (counts > 0)).sum()),
                                     total=int((counts > 0).sum()), eligible=int(ok.sum())))
                for i, c in ((1, 0), (2, 0), (2, 1)):
                    delta = boot[i] - boot[c]
                    lo, hi = np.percentile(delta[1:], [2.5, 97.5])
                    pairs.append(dict(view=view, target=target, contrast=f"{label}{i}-{label}{c}",
                                      diff=delta[0], lo=lo, hi=hi))
    return dict(groups=rows, pairs=pairs)