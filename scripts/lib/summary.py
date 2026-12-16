"""合并当次推理的实测指标。"""
import csv
import math
from pathlib import Path
import sys
from unicodedata import east_asian_width

def write(path, header, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def print_table(rows):
    def width(value):
        return sum(2 if east_asian_width(ch) in ("W", "F") else 1 for ch in value)

    widths = [max(width(value) for value in column) for column in zip(*rows)]
    for row in rows:
        print("  ".join(value + " " * (size - width(value)) for value, size in zip(row, widths)).rstrip())


def print_results(run, group, rows):
    print(f"\n[{group}]")
    if group == "scania":
        with (run/group/"表8.csv").open(encoding="utf-8-sig", newline="") as f:
            print_table(list(csv.reader(f)))
        return

    columns = {"aps": ("Accuracy", "Macro-F1"), "chassis": ("Accuracy", "Macro-F1"),
               "ncmapss": ("RMSE", "NASA-Score"), "battery": ("Mean MAE", "Mean RMSE")}[group]
    table = {}
    for r in rows:
        if r["metric"] not in columns:
            continue
        if group == "battery" and not r["scope"].startswith("RUL "):
            continue
        key = (r["scope"].split()[0], r["model"]) if group == "battery" else (r["model"],)
        digits = {"battery": 3, "ncmapss": 2}.get(group, 4)
        table.setdefault(key, {})[r["metric"]] = format(float(r["value"]), f".{digits}f") if r["value"] else "—"
    output = [(["任务", "模型"] if group == "battery" else ["模型"]) + list(columns)]
    for key, values in table.items():
        output.append([*key, *(values.get(k, "—") for k in columns)])
    print_table(output)


def main(run, groups):
    results, fields = [], ["dataset"]
    for group in groups:
        with (run/group/"metrics.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"model","metric","value","scope","seed"} <= set(reader.fieldnames or []):
                raise ValueError(f"{group} 指标表缺列")
            fields.extend(k for k in reader.fieldnames if k not in fields)
            for row in reader:
                if row["value"] and not math.isfinite(float(row["value"])):
                    raise ValueError(f"非有限指标 {group} {row}")
                results.append({**row, "dataset":group})
    write(run/"实测指标.csv", fields, results)
    for group in groups:
        print_results(run, group, (r for r in results if r["dataset"] == group))
    print(run / "实测指标.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
