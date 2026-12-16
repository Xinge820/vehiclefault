"""Score the archived or newly trained sequence classifiers on the original validation split."""
import argparse
import csv
import gc
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

PROJECT = Path(os.environ["PROJECT_ROOT"]).resolve()
ARCHIVE = Path(os.environ["ARCHIVE_ROOT"]).resolve()
WEIGHTS = Path(os.environ["WEIGHTS_DIR"]).resolve()
RUN = Path(os.environ["RUN_DIR"]).resolve()
sys.path.insert(0, str(PROJECT))


def proposed_score(task, data, ckpt, prep_path, device):
    import joblib
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader
    from src.model_pooling import ScaniaFaultModel

    if task == "aps":
        import run_aps as run
        from src.modules.bge_m3Encoder_aps import APSHybridBGEEncoder as Encoder
        dataset_cls, prep_cls = run.APSClsDataset, run.APSPreprocessor
        patch, length, width, depth, rank, scale = 10, 50, 128, 2, 16, 20.0
    else:
        import run_chassis as run
        from src.modules.bge_m3Encoder_chassis import ChassisHybridBGEEncoder as Encoder
        dataset_cls, prep_cls = run.ChassisClsDataset, run.ChassisPreprocessor
        patch, length, width, depth, rank, scale = 8, 64, 256, 3, 64, 5.0
    run.set_seed(42)
    df = pd.read_csv(data)
    train_ids, val_ids = train_test_split(sorted(df.sequence_id.unique()), test_size=.2, random_state=42)
    if prep_path is None:
        prep = prep_cls(patch_len=patch, stride=patch, max_patches=length)
        prep.fit(df[df.sequence_id.isin(train_ids)])
    else:
        prep = joblib.load(prep_path)
    records = prep.build_vehicle_sequences(df[df.sequence_id.isin(val_ids)], mode="val")
    ds = dataset_cls(records, prep)
    del df, records
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=run.collate_fn)
    bge = SimpleNamespace(model=str(PROJECT/"BAAI__bge-m3_hf"), pooling="cls", max_len=256,
                          reprog_heads=4, reprog_dropout=.1, idx_459_in_hist=[], router_scale=scale,
                          num_experts=run.NUM_CLASSES)
    cfg = SimpleNamespace(task="classification", num_classes=run.NUM_CLASSES, encoder_cls=Encoder,
                          patch_len=patch, input_channels=run.INPUT_DIM, d_model=width, nhead=4, num_layers=depth,
                          bge_cfg=bge, moe_hidden=512, moe_out=width, moe_layers=2, moe_dropout=.1,
                          lora_r=rank, lora_alpha=2*rank, num_experts=run.NUM_CLASSES)
    model = ScaniaFaultModel(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    scores = run.evaluate(model.to(device), loader, device)
    if int(scores["cm"].sum()) != len(val_ids) or len(ds) != len(val_ids):
        raise ValueError("主方法的验证序列数与数据划分不一致")
    return scores["acc"], scores["f1_macro"], len(ds)


def baseline_scores(task, data, entry, selected, scaler_path, device):
    import joblib
    import torch
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(entry.parent))
    spec = importlib.util.spec_from_file_location(f"{task}_sequence_baselines", entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if scaler_path is not None:
        scaler = joblib.load(scaler_path)

        # The historical loader fits a local scaler. Supply exactly the fit saved by this training run.
        class TrainingScaler:
            def fit(self, x):
                if x.shape[1] != scaler.n_features_in_:
                    raise ValueError("基线训练预处理器的特征数与输入不符")
                return self

            def transform(self, x):
                return scaler.transform(x)

        module.StandardScaler = TrainingScaler
    train, val = module.load_and_split(str(data), seed=42)
    del train
    dataset_cls = module.APSSeqDataset if task == "aps" else module.ChassisSeqDataset
    loader = DataLoader(dataset_cls(val), batch_size=64, shuffle=False)
    for name, ckpt in selected.items():
        if task == "aps":
            model = module.build_model(name.lower())
        else:
            model = module.build_model(name.lower(), module.INPUT_DIM, module.NUM_CLASSES, seq_len=module.TOTAL_INPUT_LEN)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
        acc, f1, _, cm = module.evaluate(model.to(device).eval(), loader, device)
        if cm.sum() != len(loader.dataset):
            raise ValueError(f"{name} 验证序列数不符")
        yield name, acc, f1, len(loader.dataset)


def write_csv(path, columns, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    tmp.replace(path)


def main(task):
    archived = WEIGHTS == ARCHIVE
    primary = WEIGHTS/task/"seed42"
    bases = WEIGHTS/"baseline/classification/权重"/task if archived else WEIGHTS/task/"baselines"
    is_aps = task == "aps"
    models = ("LSTM", "Transformer", "PatchTST") if is_aps else ("LSTM", "CNN", "Transformer", "PatchTST")
    weights = {n:bases/(("aps_" if is_aps else "") + n.lower() + "_best.pt") for n in models}
    weights["提出方法"] = primary/f"{task}_cls_best.pt"
    data = PROJECT/"dataset"/task/("scania_aps_timeseries_long.csv" if is_aps else "brake_system_timeseries_long.csv")
    entry = PROJECT/"baselines"/task/"run_baselines.py"
    for p in (entry, PROJECT/f"run_{task}.py", data, PROJECT/"BAAI__bge-m3_hf/config.json", PROJECT/"BAAI__bge-m3_hf/pytorch_model.bin"):
        if not p.is_file():
            raise FileNotFoundError(p)
    prep = None if archived else primary/"preprocessor.joblib"
    scaler = None if archived else bases/"scaler.joblib"
    missing = []
    selected = {}
    for n, p in weights.items():
        pair = prep if n == "提出方法" else scaler
        absent = [str(f) for f in (p, pair) if f is not None and not f.is_file()]
        if absent:
            missing.append([n, "缺少 " + "、".join(absent)])
        else:
            selected[n] = p
    for n, msg in missing:
        print(f"{task}/{n}: {msg}", file=sys.stderr)
    if os.environ.get("CHECK_ONLY") == "1":
        print(f"{task}: {len(selected)}/{len(weights)} 个模型权重就绪")
        if missing:
            raise SystemExit(1)
        return

    import torch
    device = torch.device(os.environ.get("DEVICE", "cuda"))
    scope = "原验证序列"
    rows = []
    expected_count = 600 if is_aps else 400
    def add(name, acc, f1, count):
        if count != expected_count:
            raise ValueError(f"{task} 应有 {expected_count} 条验证序列，实际 {count}")
        print(f"{task} {name} Accuracy={acc:.6f} Macro-F1={f1:.6f} N={count}", flush=True)
        for metric, value in (("Accuracy", acc), ("Macro-F1", f1)):
            rows.append([name, metric, value, scope, 42, f"{task}/seed42/heldout-sequences", count, str(weights[name])])

    if "提出方法" in selected:
        add("提出方法", *proposed_score(task, data, selected.pop("提出方法"), prep, device))
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if selected:
        for values in baseline_scores(task, data, entry, selected, scaler, device):
            add(*values)
    output = RUN/task
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"metrics.csv", ["model","metric","value","scope","seed","comparison_group","n","checkpoint"], rows)
    write_csv(output/"missing.csv", ["model","reason"], missing)
    if not rows:
        raise SystemExit(f"{task} 没有可评估的权重")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["aps","chassis"])
    main(parser.parse_args().dataset)
