"""对照两种历史车辆划分，给附加种子生成主模型明细。"""
import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
FIELDS = {"C-index":"c_index","IBS":"ibs","TD-AUC":"td_auc","RUL RMSE":"rul_rmse_A","RUL MAE":"rul_mae_A"}
COLUMNS = "模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致".split(",")


def main():
    for seed in (1,2):
        path = HERE/f"seed{seed}"
        log = (path/"历史评估.log").read_text().split("[Internal-Val] Results:")[-1]
        rows = []
        for source, protocol in (("表8指标.json","按训练种子划分"),("固定划分42.json","固定划分42；历史内部验证")):
            run = json.loads((path/source).read_text())
            for metric, key in FIELDS.items():
                is_rul = key.startswith("rul")
                prefix = r"\[Formula A\][^\n]*" if is_rul else ""
                original = re.search(prefix + re.escape(metric) + r":\s+([\d.]+)", log).group(1) if source=="固定划分42.json" else ""
                v = run[key]
                matches = ("是" if format(v,"."+str(len(original.partition(".")[2]))+"f")==original else "否") if original else "无同口径历史值"
                rows.append(["主模型","Scania",seed,protocol,run["events" if is_rul else "vehicles"],"事件车辆" if is_rul else "辆车",metric,original,format(v,".9f"),matches])
        with (path/"指标.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(rows)


if __name__ == "__main__":
    main()
