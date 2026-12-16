"""
扫 logs/multiseed/ 下的 chassis_<model>_seed{S}.log,
提取 Accuracy / F1 Macro / Precision / Recall, 输出 mean ± std.

支持模型:
  - LSTM, GRU (深度, run_baselines.py 输出)
  - SVM, RF   (sklearn, run_sklearn_baselines.py 输出)
"""
import re, glob, json, os
from pathlib import Path
import numpy as np
from collections import defaultdict

LOG_DIR = Path("logs/multiseed")
CKPT_DIR = Path("checkpoints/multiseed")
SEEDS = [42, 1, 2]

# 各模型在 log/json 中的关键字
DEEP_MODELS = {"LSTM": "lstm", "GRU": "gru"}
SK_MODELS   = {"SVM": "SVM (LinearSVC)", "RF": "RF (RandomForest)"}

# 深度 baseline log 模式:  最后一次 "Val ... acc: X.XXXX  F1-macro: X.XXXX"
RE_DEEP_VAL = re.compile(
    r"(?:Val|val)[^\n]*acc[^\d]*([\d.]+)[^\n]*[fF]1[^\d]*([\d.]+)"
)
RE_DEEP_PR = re.compile(
    r"(?:Precision|precision)[^\d]*([\d.]+)[^\n]*"
)


def parse_deep_log(path):
    """从深度 baseline log 中提取最后一次验证指标."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    # 取最后一次 "Val" 段的 acc / f1
    matches = list(RE_DEEP_VAL.finditer(text))
    if not matches: return None
    last = matches[-1]
    out = {"accuracy": float(last.group(1)), "f1_macro": float(last.group(2))}
    # precision/recall: 从 classification_report 抓 macro avg
    m_macro = re.search(
        r"macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
    if m_macro:
        out["precision_macro"] = float(m_macro.group(1))
        out["recall_macro"]    = float(m_macro.group(2))
        # f1 取 classification_report 里那一行更准
        out["f1_macro"]        = float(m_macro.group(3))
    return out


def parse_sklearn_json(seed):
    fp = CKPT_DIR / f"chassis_sklearn_seed{seed}" / f"results_seed{seed}.json"
    if not fp.exists(): return {}
    data = json.loads(fp.read_text(encoding="utf-8"))
    return {r["name"]: r for r in data.get("results", [])}


def fmt(arr, p=4):
    if len(arr) == 0: return "—"
    m, s = np.mean(arr), np.std(arr, ddof=0)
    return f"{m:.{p}f} ± {s:.{p}f}"


# ────────────────────────────────────────────────────
# 收集
# ────────────────────────────────────────────────────
results = defaultdict(lambda: defaultdict(list))

for seed in SEEDS:
    # Deep
    for disp, key in DEEP_MODELS.items():
        m = parse_deep_log(LOG_DIR / f"chassis_{key}_seed{seed}.log")
        if m:
            for k, v in m.items():
                results[disp][k].append(v)
    # Sklearn
    sk = parse_sklearn_json(seed)
    for disp, key in SK_MODELS.items():
        if key in sk:
            for k in ("accuracy","f1_macro","precision_macro","recall_macro"):
                if k in sk[key]:
                    results[disp][k].append(sk[key][k])


# 打印
print(f"{'Baseline':<10}{'Accuracy':<22}{'F1 Macro':<22}{'Precision':<22}{'Recall':<22}")
print("-" * 98)
for name in ("LSTM","GRU","SVM","RF"):
    r = results[name]
    print(f"{name:<10}"
          f"{fmt(r.get('accuracy', [])):<22}"
          f"{fmt(r.get('f1_macro', [])):<22}"
          f"{fmt(r.get('precision_macro', [])):<22}"
          f"{fmt(r.get('recall_macro', [])):<22}")

print()
print("Raw seeds:")
for name in ("LSTM","GRU","SVM","RF"):
    r = results[name]
    print(f"  {name}: acc={r.get('accuracy',[])}, f1={r.get('f1_macro',[])}")
