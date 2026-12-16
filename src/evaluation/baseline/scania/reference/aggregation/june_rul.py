"""
扫描 logs/multiseed/*.log, 按 baseline 提取每个 seed 的关键指标, 输出 mean±std 主表行.

深度 baseline (run_scania_update.py / svm_rnn) 的输出格式:
    [Val-Int] C-index: ... | IBS: ... | TD-AUC: ...
      > TTE RMSE: ...
      > TTE MAE:  ...
      > RUL RMSE: ...
      > RUL MAE:  ...

ML baseline (run_scania4ml_update.py) 走 TTE-aligned (last snapshot) 那一段:
    [<NAME> | TTE-aligned (last snapshot)]
      > C-index (vs TTE): ...
      > RUL RMSE: ...
      > RUL MAE: ...
"""
import re, glob, os
import numpy as np
from collections import defaultdict

LOG_DIR = "logs/multiseed"

# baseline 名称 → log 文件前缀（不含 seed）
BACKBONES = {
    "PatchTST":     "patchtst",
    "iTransformer": "itransformer",
    "TimesNet":     "timesnet",
    "LSTM":         "lstm",
    "GRU":          "gru",
    "RSF":          "rsf",
    "GBSA":         "gbsa",
    "CoxPH":        "coxph",
}
SEEDS = [42, 1, 2]

# 取最后一次 Val-Int 段 (early-stop 时同一 log 会有多次 Val-Int)
RE_VAL_INT_BLOCK = re.compile(r"\[Val-Int[^\]]*\][\s\S]*?(?=\n\[|\Z)", re.M)
# 取最后一段 TTE-aligned (ML)
RE_TTE_ALIGNED   = re.compile(r"\[[A-Za-z]+\s*\|\s*TTE-aligned[^\]]*\][\s\S]*?(?=\n[-=]{20,}|\Z)", re.M)

DEEP_PATS = {
    "C-index":  r"C-index:\s*([\d.]+)",
    "IBS":      r"IBS:\s*([\d.]+)",
    "TD-AUC":   r"TD-AUC:\s*([\d.]+)",
    "RUL RMSE": r"RUL RMSE:\s*([\d.]+)",
    "RUL MAE":  r"RUL MAE:\s*([\d.]+)",
}
ML_PATS = {
    "C-index":  r"C-index(?:\s*\(vs TTE\))?:\s*([\d.]+)",
    "RUL RMSE": r"RUL RMSE:\s*([\d.]+)",
    "RUL MAE":  r"RUL MAE:\s*([\d.]+)",
}


def parse_log(path, is_ml):
    """从一个 log 中提取最后一次评估的指标 dict."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    # 优先 ML 的 TTE-aligned 段
    block_text = None
    if is_ml:
        matches = RE_TTE_ALIGNED.findall(txt)
        if matches: block_text = matches[-1]
    else:
        matches = RE_VAL_INT_BLOCK.findall(txt)
        if matches: block_text = matches[-1]
    if not block_text:
        return None
    pats = ML_PATS if is_ml else DEEP_PATS
    out = {}
    for k, p in pats.items():
        m = re.search(p, block_text)
        if m:
            try: out[k] = float(m.group(1))
            except: pass
    return out if out else None


def fmt(arr, p):
    if len(arr) == 0: return "—"
    m, s = np.mean(arr), np.std(arr, ddof=0)
    return f"{m:.{p}f} ± {s:.{p}f}"


print(f"{'Baseline':<14}{'C-index':<22}{'IBS':<22}{'TD-AUC':<22}{'RUL RMSE':<22}{'RUL MAE':<22}")
print("-" * 124)

for name, prefix in BACKBONES.items():
    is_ml = name in ("RSF", "GBSA", "CoxPH")
    coll = defaultdict(list)
    for seed in SEEDS:
        path = os.path.join(LOG_DIR, f"{prefix}_seed{seed}.log")
        m = parse_log(path, is_ml=is_ml)
        if m is None:
            continue
        for k, v in m.items():
            coll[k].append(v)
    cidx = fmt(coll.get("C-index", []), 4)
    ibs  = fmt(coll.get("IBS", []), 4) if not is_ml else "—"
    tda  = fmt(coll.get("TD-AUC", []), 4) if not is_ml else "—"
    rmse = fmt(coll.get("RUL RMSE", []), 2)
    mae  = fmt(coll.get("RUL MAE", []), 2)
    print(f"{name:<14}{cidx:<22}{ibs:<22}{tda:<22}{rmse:<22}{mae:<22}")

print()
print("(深度 baseline 来自 [Val-Int] 内部验证段；ML baseline 来自 TTE-aligned (last snapshot) 段)")
