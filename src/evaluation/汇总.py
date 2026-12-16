"""合并各个复测入口生成的逐项指标和基线权重清单。"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baseline"


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if not reader.fieldnames or any(None in row or None in row.values() for row in rows):
            raise ValueError(f"CSV 列数异常 {path}")
        return reader.fieldnames, rows


def write_table(path, header, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def merge(tables, *, inventory=False):
    headers = None
    combined = []
    for table in sorted(tables):
        columns, rows = read_table(table)
        if headers is None:
            headers = columns
        if columns != headers:
            raise ValueError(f"表头不一致 {table}")
        if inventory:
            for row in rows:
                if row["归档文件"]:
                    weight = table.parent / row["归档文件"]
                    if not weight.is_file():
                        raise FileNotFoundError(weight)
                    row["归档文件"] = str(weight.relative_to(BASELINE))
        combined.extend(rows)
    if headers is None:
        raise ValueError("未找到可合并的表")
    return headers, combined


def main():
    tables = sorted(ROOT.rglob("指标.csv"))
    columns, all_rows = merge(tables)
    baseline_tables = [table for table in tables if table.is_relative_to(BASELINE)]
    if baseline_tables:
        _, rows = merge(baseline_tables)
        write_table(BASELINE / "基线指标.csv", columns, rows)
    inventories = sorted(BASELINE.glob("*/清单.csv"))
    if inventories:
        header, entries = merge(inventories, inventory=True)
        write_table(BASELINE / "权重清单.csv", header, entries)
    write_table(ROOT / "汇总.csv", columns, all_rows)


if __name__ == "__main__":
    main()
