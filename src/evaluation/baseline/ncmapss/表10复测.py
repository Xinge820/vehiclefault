"""Re-evaluate DS02 using the six-engine preprocessing in the January training source."""
import argparse
import json
from pathlib import Path

import numpy as np
from 复测 import CONFIG, HERE, PROJECT, SPLITS, evaluate, preprocess_pipeline, tsl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prepared", type=Path, help="同一 HDF5 和六台开发发动机预处理生成的临时目录")
    args = parser.parse_args()
    tsl.set_seed(42)
    units = [2, 5, 10, 16, 18, 20]
    h5 = PROJECT/"assets/dataset/N_CMAPSS/N-CMAPSS_DS02-006.h5"
    if args.prepared:
        if (args.prepared/"READY").read_text().splitlines() != [str(h5), str(units)]:
            raise ValueError("预处理来源或开发集编号不符")
        evaluation_ids = [u for ids in SPLITS.values() for u in ids]
        x = {u:np.load(args.prepared/f"x{u}.npy", mmap_mode="r") for u in evaluation_ids}
        y = {u:np.load(args.prepared/f"y{u}.npy", mmap_mode="r") for u in evaluation_ids}
    else:
        df, cols, x, y, cycle, normalizer, scaler = preprocess_pipeline(str(h5), train_units=units)
        del df, cycle, normalizer, scaler
    directory = HERE / "历史预处理复测"
    directory.mkdir(exist_ok=True)
    for key in CONFIG:
        result = evaluate(key,args.device,x,y)
        result.update(model=key,fit_units=units,device=args.device,input=str(h5))
        tmp = directory / (key+".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        tmp.replace(directory/(key+".json"))


if __name__ == "__main__":
    main()
