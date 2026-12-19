"""Check E361 aggregate tables with Python 3.10+ (no third-party packages or model inputs)."""
from argparse import ArgumentParser
import csv
from math import isclose
from pathlib import Path
from statistics import mean

TABLES = Path(__file__).resolve().parent / "tables"


def load(name, folder=TABLES):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Empty or malformed table {name}")
    return rows


def subset(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]


def one(rows, **keys):
    row, = subset(rows, **keys)
    return row


def close(actual, expected, label):
    if not isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{label} mismatch: {actual} vs {expected}")


def compare_replay(folder, with_future):
    keys = dict(student="seed group", loss="seed", silhouette="seed classes",
                alignment="seed teacher", matrix="seed route")
    if with_future:
        keys.update(groups="view target group", pairs="view target contrast")
    for name, group in keys.items():
        reference, replay = load(name), load(name, folder)
        close(len(replay), len(reference), name)
        for row in reference:
            match = one(replay, **{k: row[k] for k in group.split()})
            for col, v in row.items():
                if col not in group.split():
                    close(match[col], v, f"{name}.{col}")
        print(f"{name}: {len(reference)} replay rows matched")


def check_scania():
    selection, alignment = load("student"), load("alignment")
    matrix, geometry = load("matrix"), load("silhouette")
    for seed in (1, 2, 42):
        overall = one(selection, seed=seed, group="all")
        diff = one(selection, seed=seed, group="disagree")
        rows = subset(alignment, seed=seed)
        close(overall["n"], 2941, "plan vehicles")
        close(overall["events"], 146, "plan events")
        close(one(load("loss"), seed=seed)["err"], 0, "original survival curves")
        close(sum(int(r["n"]) for r in rows), overall["n"], "teacher counts")
        agree = 0
        for i in range(3):
            rec = one(rows, teacher=i)
            agree += int(rec[f"N{i}"])
            close(sum(int(r[f"N{i}"]) for r in rows),
                  one(matrix, seed=seed, route=i)["n"], "expert counts")
            for j in range(3):
                close(int(rec[f"N{j}"]) / int(rec["n"]), rec[f"R{j}"], "route share")
        close(agree + int(diff["n"]), overall["n"], "disagreements")
        for r in (overall, diff):
            close(float(r["R"]) - float(r["T"]), r["delta"], "C difference")
    overall = subset(geometry, classes="T012")
    close(len(overall), 3, "model seeds")
    print("Scania plan silhouette H/Z/B", *(round(mean(float(r[k]) for r in overall), 6)
                                              for k in "HZB"))
    for row in load("pairs"):
        left, right = row["contrast"].split("-")
        values = subset(load("groups"), target=row["target"], view=row["view"])
        gap = float(one(values, group=left)["mean"]) - float(one(values, group=right)["mean"])
        close(gap, row["diff"], row["contrast"])
    controls = load("scania_controls")
    for key, schedules in (("paired", 9), ("reference", 18)):
        swaps = subset(load("scania_swap"), model=key)
        for effect in subset(swaps, group="all"):
            name = effect["effect"]
            parts = [one(swaps, effect=name, group="share_"+g) for g in ("AA", "AD", "DD")]
            close(sum(float(p["delta"]) for p in parts), effect["delta"], "pair shares")
            per = subset(load("scania_swap_schedules"), model=key, effect=name)
            close(len(per), schedules, "schedule count")
            close(mean(float(p["value"]) for p in per), effect["delta"], "schedule mean")
        if key == "paired":
            def c(fusion, routing):
                return float(one(controls, stratum="all", metric="C", fusion=fusion, routing=routing)["value"])
            for b in ("wb", "wx"):
                compare_paths(c("w", "w"), c("w", b), c(b, "w"), c(b, b),
                              {k: one(swaps, group="all", effect=f"{b}_{k}")["delta"]
                               for k in ("total", "route", "fusion")})


def compare_paths(aa, ab, ba, bb, values):
    close(aa - bb, values["total"], "total")
    close(((aa - ab) + (ba - bb)) / 2, values["route"], "route")
    close(((aa - ba) + (ab - bb)) / 2, values["fusion"], "fusion")


def check_engine():
    controls = load("engine_controls")
    for row in load("engine_differences"):
        d = one(controls, scope=row["scope"], arm="domain")
        b = one(controls, scope=row["scope"], arm=row["control"])
        close(float(b["rmse"]) - float(d["rmse"]), row["gain"], "paired RMSE")
        close(float(row["teacher_gap"]) + float(row["added"]), row["gain"], "route increment")
    for row in load("engine_probes"):
        units = subset(load("engine_probes_by_unit"), view=row["view"], stratum=row["stratum"])
        close(len({r["unit"] for r in units}), 6, "development engines")
        for k in ("C", "CH", "CZ", "CB", "CR", "CHZ", "CHZB"):
            close(mean(float(r[k]) for r in units), row[k], f"probe {k}")
    theta = one(load("engine_probes"), view="closest", stratum="all")
    print("DS02 theta R2 controls / +route", theta["C"], theta["CR"])
    for group in "PTR":
        rows = subset(load("engine_matrix"), group=group)
        close(sum(int(r["n"]) for r in rows), 5196, "engine window count")
    swap = load("engine_swap")
    for view in ("closest", "first"):
        for scope in ("all", "disagreement"):
            for bank in ("books", "random"):
                rows = subset(swap, view=view, scope=scope, bank=bank)
                v = {r["metric"]: float(r["mean"]) for r in rows}
                # Reverse the sign for RMSE so positive values favor the original.
                compare_paths(-v["AA"], -v["AB"], -v["BA"], -v["BB"], v)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--future", action="store_true", help="Compare follow-up tables too.")
    args = parser.parse_args()
    if args.future and not args.replay:
        parser.error("--future requires --replay")
    check_scania()
    check_engine()
    if args.replay:
        compare_replay(args.replay, args.future)
    print("E361 checks passed")