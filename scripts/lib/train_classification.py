"""Train the sequence classifiers for tables 12 and 16 using their original programs."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT = Path(os.environ["PROJECT_ROOT"]).resolve()
RUN = Path(os.environ["RUN_DIR"]).resolve()
DEVICE = os.environ.get("DEVICE", "cuda")
sys.path.insert(0, str(ROOT))


def run_program(script, options, scaler_class, preproc_file, use_chassis_encoder=False):
    import joblib

    original_fit = scaler_class.fit
    def save_fit(self, *args, **kwargs):
        result = original_fit(self, *args, **kwargs)
        temp = preproc_file.with_suffix(".tmp")
        joblib.dump(self, temp)
        temp.replace(preproc_file)
        return result

    original_parse = argparse.ArgumentParser.parse_args
    def save_options(self, *args, **kwargs):
        config = original_parse(self, *args, **kwargs)
        preproc_file.with_suffix(".config.json").write_text(json.dumps({
            "source": str(script), "arguments": vars(config), "preprocessor": preproc_file.name,
            "encoder": "ChassisHybridBGEEncoder" if use_chassis_encoder else None
        }, ensure_ascii=False, indent=2) + "\n")
        return config

    with ExitStack() as stack:
        if use_chassis_encoder:
            from src import model_pooling
            from src.modules.bge_m3Encoder_chassis import ChassisHybridBGEEncoder
            stack.enter_context(patch.object(model_pooling, "HybridBGEEncoder", ChassisHybridBGEEncoder))
        stack.enter_context(patch.object(scaler_class, "fit", save_fit))
        stack.enter_context(patch.object(argparse.ArgumentParser, "parse_args", save_options))
        stack.enter_context(patch.object(sys, "argv", [str(script), *map(str, options)]))
        stack.enter_context(patch.object(sys, "path", [str(script.parent), *sys.path]))
        runpy.run_path(str(script), run_name="__main__")


def main(task):
    is_aps = task == "aps"
    data = ROOT / "dataset" / task / ("scania_aps_timeseries_long.csv" if is_aps else "brake_system_timeseries_long.csv")
    main_py = ROOT / f"run_{task}.py"
    base_py = ROOT / "baselines" / task / "run_baselines.py"
    bge = ROOT/"BAAI__bge-m3_hf"
    for f in (data, main_py, base_py, bge/"config.json", bge/"pytorch_model.bin"):
        if not f.is_file():
            raise FileNotFoundError(f)
    if os.environ.get("CHECK_ONLY") == "1":
        print(f"{task}: 主方法与表中基线的训练输入及源程序均存在")
        return

    from sklearn.preprocessing import StandardScaler
    if is_aps:
        from src.data.preprocess_aps import APSPreprocessor as PrimaryPreprocessor
    else:
        from src.data.preprocess_chassis import ChassisPreprocessor as PrimaryPreprocessor

    dest = RUN/"weights"/task
    if (dest/"seed42").exists() or (dest/"baselines").exists():
        raise FileExistsError(f"已有训练产物，请使用新的运行编号：{dest}")
    primary = dest/"seed42"
    base = dest/"baselines"
    primary.mkdir(parents=True)
    base.mkdir()
    common = ["--train_csv", data, "--device", DEVICE, "--seed", "42"]
    options = [*common, "--bge_model", bge, "--save_path", primary/f"{task}_cls_best.pt"]
    if not is_aps:
        # The paper checkpoint uses the five-expert chassis encoder and its original launcher.
        options.extend("--num_experts 5 --epochs 200 --batch_size 64 --lr 2e-4 --weight_decay 5e-3 --patience 25 --patch_len 8 --max_patches 64 --rformer_dim 256 --rformer_head 4 --rformer_layer 3 --moe_hidden 512 --moe_out 256 --moe_layers 2 --lora_r 64 --lora_alpha 128 --router_scale 5 --reprog_heads 4 --label_smoothing 0".split())
    run_program(main_py, options, PrimaryPreprocessor, primary/"preprocessor.joblib", not is_aps)
    models = "lstm,transformer,patchtst" if is_aps else "lstm,cnn,transformer,patchtst"
    run_program(base_py, [*common, "--models", models, "--ckpt_dir", base], StandardScaler, base/"scaler.joblib")
    saved = [primary/f"{task}_cls_best.pt", primary/"preprocessor.joblib", base/"scaler.joblib"]
    for name in models.split(","):
        saved.append(base/(("aps_" if is_aps else "") + name + "_best.pt"))
    for path in saved:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"训练未保存预期文件 {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["aps", "chassis"])
    main(parser.parse_args().dataset)
