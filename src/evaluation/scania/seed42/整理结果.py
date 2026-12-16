"""Compare seed 42 with the original logs."""
import csv
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ["模型", "数据集", "种子", "评估口径", "评估对象数", "单位", "指标", "历史值", "实测值", "日志精度一致"]


def write_table(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def compare():
    rows = []

    def record(stage, count, metric, reference, actual):
        if not math.isfinite(actual):
            raise ValueError(f"{stage} {metric} 得到非有限数值 {actual}")
        digits = len(reference.partition(".")[2])
        same = format(actual, f".{digits}f") == reference
        rows.append(dict(zip(COLUMNS, ["主模型", "Scania", 42, stage, count, "辆车", metric,
                                      reference, f"{actual:.9f}", "是" if same else "否"])))

    training = json.loads((HERE / "training_validation.json").read_text())
    downstream = json.loads((HERE / "downstream.json").read_text())["metrics"]
    reference = HERE / "历史日志"
    train_log = (reference / "train_seed42.log").read_text()
    val_log = (reference / "eval_seed42.log").read_text()
    # Each improvement follows the metrics for that epoch. Select the final improvement.
    before_last_best, marker, _ = train_log.rpartition("--> New Best!")
    if not marker:
        raise ValueError("训练日志缺少最佳检查点记录")
    best_nll, best_c = re.findall(r"> NLL: ([\d.]+), C-index: ([\d.]+)", before_last_best)[-1]
    record("训练选模验证", training["vehicles"], "NLL", best_nll, training["metrics"]["nll"])
    record("训练选模验证 A", training["c_index_sample"], "C-index", best_c, training["metrics"]["c_index"])

    for stage, key in [("Official-Val", "official_val"), ("Official-Test", "official_test")]:
        block = val_log.split(f"[{stage}] Report:", 1)[1]
        for metric, name in [("Avg Cost", "avg_cost"), ("F1 Macro", "f1_macro")]:
            ref = re.search(rf"> {metric}:\s*([\d.]+)", block)[1]
            record(stage, downstream[key]["n"], metric, ref, downstream[key][name])

    internal = downstream["internal_val"]
    block = val_log.split("[Internal-Val] Results:", 1)[1]
    for metric, name in [("C-index", "c_index"), ("IBS", "ibs"), ("TD-AUC", "td_auc")]:
        ref = re.search(rf"> {metric}:\s*([\d.]+)", block)[1]
        record("下游内部验证", internal["n"], metric, ref, internal[name])
    line = next(line for line in block.splitlines() if "[Formula A]" in line)
    for metric in ("TTE RMSE", "TTE MAE", "RUL RMSE", "RUL MAE"):
        ref = re.search(rf"{metric}:\s*([\d.]+)", line)[1]
        name = metric.lower().replace(" ", "_") + "_a"
        record("下游内部验证 A（已发生故障）", internal["events"], metric, ref, internal[name])
    return rows


if __name__ == "__main__":
    write_table(HERE / "指标.csv", compare())
