"""将用户给出的论文值与各任务已落盘的推理输出逐项对照。"""
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = HERE / "论文原表.csv"
C = ROOT / "baseline/scania/classical/snapshot/表8经典.json"
T = ROOT / "baseline/scania/表8时序.json"
NAMES = {"C-index": "c_index", "IBS": "ibs", "TD-AUC": "td_auc", "RMSE": "rmse", "MAE": "mae"}
DS02 = {"BiLSTM": "ncmapss_ds02_bilstm", "TimesNet": "ncmapss_ds02_timesnet",
        "iTransformer": "ncmapss_ds02_itransformer", "PatchTST": "ncmapss_patchtst_baseline"}
COLS = ["表", "数据集", "模型", "指标", "论文值", "论文标准差", "实测值", "实测标准差", "其他实测", "历史记录", "核对结果", "口径", "文件"]
EXACT, DIFF, PARTIAL, MISSING, NA = "按论文精度一致", "实测有差异", "仅部分种子", "缺匹配实现或权重", "论文未报"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def ref(path):
    return str(path.relative_to(ROOT))


def number(value):
    return "" if value is None else f"{float(value):.12g}"


def display(value, target):
    return format(float(value), f".{len(target.partition('.')[2])}f")


def record(r, path, note, value=None, sd=None, other="", historical="", status=None):
    pm, ps = r["论文值"], r["论文标准差"]
    if status is None:
        status = EXACT if display(value, pm) == pm and (not ps or display(sd, ps) == ps) else DIFF
    return dict(r, 实测值=number(value), 实测标准差=number(sd), 其他实测=other, 历史记录=historical,
                核对结果=status, 口径=note, 文件=ref(path))


def by_metric(path, **conditions):
    rows = [r for r in read(path) if all(r[k] == v for k, v in conditions.items())]
    if len(rows) != 1:
        raise ValueError((path, conditions, len(rows)))
    return float(rows[0]["实测值"])


def main_scania(r):
    metric = r["指标"]
    key = {"RMSE": "rul_rmse_A", "MAE": "rul_mae_A"}.get(metric, NAMES[metric])
    path = ROOT/"scania"
    # The publication logs and the saved May summary predate different versions of the split code.
    seeds = (1, 2, 42)
    rows = [load(path/f"seed{s}/表8指标.json") for s in seeds]
    values = [x[key] for x in rows]
    other = "按模型种子划分 " + "；".join(f"{s}={v:.7g}" for s, v in zip(seeds, values))
    fixed = [path/f"seed{s}"/("固定划分42.json" if s != 42 else "表8指标.json") for s in seeds]
    vals = [load(p)[key] for p in fixed]
    other += f"；按模型种子聚合 {mean(values):.7g}±{pstdev(values):.7g}；固定划分逐次 " + ", ".join(f"{s}={v:.7g}" for s,v in zip(seeds,vals))
    original = []
    for s in seeds:
        log = path/f"seed{s}"/("历史日志/eval_seed42.log" if s == 42 else "历史评估.log")
        lines = log.read_text().split("[Internal-Val] Results:")[-1]
        pat = rf"{re.escape(metric)}:\s+([\d.]+)" if metric not in ("RMSE","MAE") else rf"\[Formula A\][^\n]*RUL {metric}:\s+([\d.]+)"
        original.append(float(re.search(pat, lines).group(1)))
    history = "单次日志 " + ", ".join(map(str,original)) + f"；总体 {mean(original):.7g}±{pstdev(original):.7g}"
    if metric in ("C-index", "IBS", "TD-AUC"):
        archive = (path/"历史多种子汇总.txt").read_text().split("[Internal-Val]")[-1]
        match = re.search(r"^"+re.escape(metric)+r"\s+([\d.]+) ± ([\d.]+)",archive,re.M)
        history += f"；较早多种子汇总 {match[1]}±{match[2]}"
    note = "三份原权重在同一批4710辆内部验证车辆上评估；总体标准差；公式 A 的 RUL 误差取484辆事件车。历史单次日志用于核实划分。"
    digits = 2 if metric in ("RMSE","MAE") else 4
    printed = [float(f"{v:.{digits}f}") for v in vals]
    other += f"；原始全精度汇总 {mean(vals):.9g}±{pstdev(vals):.9g}"
    return record(r,path,note+"原汇总脚本读取单次日志显示值。",mean(printed),pstdev(printed),other,history)


def scania(r):
    model, metric = r["模型"], r["指标"]
    if model == "提出方法":
        return main_scania(r)
    if model in ("RSF", "SSVM", "GBSA", "CPH"):
        if r["论文值"] == "—":
            return record(r,C,"原实验未报告经典基线的 IBS。",status=NA)
        entry = load(C)["models"][model]["metrics"][metric]
        archived = entry["archived"]
        history = f"现存日志 n={archived['n']}，{archived['display_mean']}±{archived['display_sd']}" if archived and archived["sd"] is not None else "现存日志不足以计算多次离差"
        actual = "；".join(f"seed{k}={v:.8g}" for k,v in entry["actual"].items())
        return record(r,C,"205维随机快照；现存原权重仅覆盖一个种子。详见逐次来源。",other=actual,historical=history,status=PARTIAL)
    entry = load(T)["models"][model]
    m = entry["metrics"][NAMES[metric]]
    hmean, hstd = m.get("history_mean"), m.get("history_std")
    history = (number(hmean)+"±"+number(hstd)) if hmean is not None else ""
    other = []
    for k, v in entry["seeds"].items():
        measured = v.get("measured") or {}
        value = measured.get(NAMES[metric])
        if isinstance(value, (float, int)):
            other.append(f"{k}={value:.8g}")
    note = m.get("notes", "") or entry.get("notes", "")
    if not isinstance(note,str):
        note = json.dumps(note,ensure_ascii=False)
    value, sd = m["mean"], m["std"]
    if model == "LSTM":
        # The paper reports three archived training runs. Distinct evaluation splits are not assumed.
        value, sd = m["training_label_mean"], m["training_label_std"]
        note = "按三份不同权重（训练目录标签42、1、2）计算样本标准差。实际车辆划分依次为42、1、1；原始随机种子身份未独立核实。"
    return record(r,T,note,value,sd,"；".join(other),history,PARTIAL if value is None else None)


def ds02(r):
    metric, model = r["指标"], r["模型"]
    mk = "RMSE" if metric == "RMSE" else "NASA(sum)"
    base = ROOT/"baseline/ncmapss"
    if model == "RSF":
        p = base/"trees/README.md"
        diagnostic = base/"trees/rf_metrics.csv"
        note = "报告写随机生存森林；现有 DS02 原入口提供普通随机森林回归。"
        extra = ""
        if diagnostic.exists():
            row, = [x for x in read(diagnostic) if x["指标"] == mk and x["评估口径"]=="测试集/全部窗口"]
            val = float(row["实测值"])
            extra = f"普通 RF 对照 {val:.9g}"
            agrees = display(val, r["论文值"]) == r["论文值"]
            note += f"普通 RF 的 {row['评估对象数']} 个测试窗口实测与论文数值" + ("在显示精度一致。" if agrees else "有差异。")
        return record(r,p,note,other=extra,status=MISSING)
    if model == "提出方法":
        p = ROOT/"ncmapss/seed42/复测结果.json"
        k = "rmse_all_windows" if metric == "RMSE" else "nasa_sum_all_windows"
        splits = load(p)["复测"]
        value = splits["测试"]["指标"]["overall"][k]
        val = splits["验证"]["指标"]["overall"][k]
        n, nv = splits["测试"]["窗口数"], splits["验证"]["窗口数"]
    elif model == "XGBoost":
        p = base/"trees/metrics.csv"
        rows = [x for x in read(p) if x["指标"] == mk and "XGBoost" in x["模型"]]
        test, = [x for x in rows if x["评估口径"] == "测试集/全部窗口"]
        v, = [x for x in rows if x["评估口径"] == "验证集/全部窗口"]
        value, val = float(test["实测值"]),float(v["实测值"])
        n,nv = test["评估对象数"],v["评估对象数"]
    else:
        directory = "历史预处理复测" if model == "BiLSTM" else "结果"
        p = base/directory/(DS02[model]+".json")
        s = load(p)["splits"]
        value,val = s["测试"]["all"][mk],s["验证"]["all"][mk]
        n,nv = s["测试"]["n"],s["验证"]["n"]
    note = f"测试发动机11、14、15，{n}个窗口；验证发动机18、20，{nv}个窗口。"
    if model == "XGBoost":
        note += "原程序重新训练，已保存并独立加载。"
    elif model in DS02:
        note += ("1月源码：六台开发发动机拟合。" if model == "BiLSTM" else "2月3日运行代码缓存：四台训练发动机拟合。") + "精确训练版本未随权重存档。"
    extra = f"验证 {val:.9g}"
    if model in DS02:
        alternate = "结果" if directory == "历史预处理复测" else "历史预处理复测"
        a = load(base/alternate/(DS02[model]+".json"))
        extra += f"；另一历史版本（拟合{len(a['fit_units'])}台）测试 {a['splits']['测试']['all'][mk]:.9g}"
    return record(r,p,note,value,other=extra)


def other_tasks(r):
    model, metric, table = r["模型"], r["指标"], r["表"]
    if table == "14":
        k = metric.removeprefix("Mean ")
        if model == "提出方法":
            p = ROOT/"battery/results.json"
            v = load(p)["macro"][k]
        else:
            p = ROOT/"baseline/battery/指标.csv"
            v = by_metric(p, 模型={"LINEAR":"Ridge", "RF":"RandomForest"}.get(model,model),评估口径="RUL 四折等权平均",指标=k)
        return record(r,p,"四次留一电池的指标等权平均。",v)
    if model == "提出方法":
        p = ROOT/("chassis" if table == "12" else "aps")/"seed42/复测结果.json"
        v = load(p)["metrics"][metric]
    else:
        p = ROOT/"baseline/classification/指标.csv"
        v = by_metric(p, 数据集="底盘" if table=="12" else "模拟 APS",模型="基线 "+model,评估口径="原验证序列",指标=metric)
    return record(r,p,("400" if table=="12" else "600")+" 条原验证序列。",v)


def main():
    rows = read(PAPER)
    if len(rows) != 98 or len({(r["表"],r["模型"],r["指标"]) for r in rows}) != 98:
        raise ValueError("应有34个模型行、98个不重复指标位置")
    results = [(scania if r["表"] == "8" else ds02 if r["表"] == "10" else other_tasks)(r) for r in rows]
    tmp = HERE/"逐项对照.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=COLS); w.writeheader(); w.writerows(results)
    tmp.replace(HERE/"逐项对照.csv")
    lines = ["# 论文五张表的复现对照", "", "34 个模型行中含 29 个基线行、5 个主方法行。按用户提供的显示精度逐项比较。表 8 同时比较均值与标准差。", "",
             "[论文原表](./论文原表.csv) · [逐项对照及原始输出路径](./逐项对照.csv) · [权重清单](../baseline/权重清单.csv)", "",
             "| 表 | 指标位置 | 一致 | 有差异 | 仅部分种子 | 缺匹配实现或权重 | 论文未报 |","|---|---:|---:|---:|---:|---:|---:|"]
    for t in ("8","10","12","14","16"):
        group = [r for r in results if r["表"] == t]
        counts = Counter(r["核对结果"] for r in group)
        lines.append("| " + " | ".join(map(str,[t+" "+group[0]["数据集"],len(group),*[counts[c] for c in (EXACT,DIFF,PARTIAL,MISSING,NA)]]))+" |")
    baseline = [r for r in results if r["模型"] != "提出方法" and r["论文值"] != "—"]
    count = sum(r["核对结果"] == EXACT for r in baseline)
    lines += ["", f"单看基线，29 个模型行共报告 {len(baseline)} 个数值，有 {count} 个指标与论文在显示精度上一致。表 8 每组均值和标准差合计作一个指标。"]
    for t in ("8","10","12","14","16"):
        group = [r for r in results if r["表"] == t]
        lines += ["", "## 表 "+t+" "+group[0]["数据集"],"", "| 模型 | 指标 | 论文 | 实测 | 核对 |","|---|---|---:|---:|---|"]
        for r in group:
            expected = r["论文值"] + ("±"+r["论文标准差"] if r["论文标准差"] else "")
            actual = (display(r["实测值"],r["论文值"]) + ("±"+display(r["实测标准差"],r["论文标准差"]) if r["实测标准差"] else "")) if r["实测值"] else (r["其他实测"] or "—")
            lines.append(f'| {r["模型"]} | {r["指标"]} | {expected} | {actual} | {r["核对结果"]} |')
    lines += ["","表 8 的逐种子实测和原日志重算保存在不同列。部分经典基线只有一份可核实权重。时序基线按原日志口径核对寿命误差，部分为 TTE；主方法为公式 A 的 RUL。比较这些绝对误差时须同时查看预测目标。LSTM 三份权重均已复测，两个训练目录对应相同车辆划分，表中按三次训练运行聚合。","",
              "表 10 的 NASA-SCORE 为测试窗口罚分之和，窗口数和验证结果见逐项对照。表 14 的 LINEAR 对应原程序 Ridge。表 16 的制动系统对应模拟 APS 六分类。",""]
    lines += ["### 可追溯的差异", "",
              "- 表 8 主方法按照原汇总脚本读取三次实测的日志显示精度，五项均对上论文。[单次与汇总记录](../scania/)", "",
              "- 表 8 的 PatchTST 从三份最佳权重加载得到的五个指标都与论文不同。已有日志中，种子 42 取最佳轮、种子 1 和 2 取最后轮，可以复算出论文五项。后两次最后轮的独立权重尚缺。[时序逐种子证据](../baseline/scania/表8时序.json)", "",
              "- 表 10 主模型的测试结果与权重内记录吻合。历史《基于人工智能的车辆故障识别方法-数据集补充》表 6 列的是 5.27 / 8825，对应现有权重的验证结果；正文另引 5.83 / 7452。用户提供的表 10 原值已保留。[主模型分集复测](../ncmapss/seed42/README.md)", "",
              "- 表 16 主方法在 600 条验证序列上判对 546 条，论文准确率按四位小数对应 547 条。原始逐样本预测未保存，无法定位到哪一条序列发生变化。[实测混淆矩阵](../aps/seed42/复测结果.json)", ""]
    (HERE/"README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
