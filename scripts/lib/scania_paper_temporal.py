"""Score one checkpoint per temporal baseline with its original Table 8 evaluator."""
from contextlib import redirect_stdout
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader


def _saved_run_inputs(entry, data, hist):
    state = torch.load(entry["prep"], weights_only=False, map_location="cpu")
    prep = hist.ScaniaTransformerPreprocessor(patch_len=4, stride=4, max_patches=32)
    prep.diff_scaler = state["diff_scaler"]
    prep.spec_vocab = state["spec_vocab"]
    prep.spec_num_classes = {key: len(vocab) for key, vocab in prep.spec_vocab.items()}
    prep.is_fitted = True
    labels = pd.read_csv(data / "train_tte.csv")
    spec = pd.read_csv(data / "train_specifications.csv")
    _, selected = train_test_split(list(set(labels.vehicle_id)), test_size=.2, random_state=entry["split"])
    chunks = pd.read_csv(data / "train_operational_readouts.csv", chunksize=100_000)
    readings = pd.concat([c[c.vehicle_id.isin(selected)] for c in chunks], ignore_index=True)
    records = prep.build_vehicle_sequences(readings, spec[spec.vehicle_id.isin(selected)],
                                          labels[labels.vehicle_id.isin(selected)], mode="train")
    return prep, records, state["bin_edges"], state["T_max"]


def score(entries, project, archive, device, archived):
    base = archive / "baseline/scania"
    sys.path.insert(0, str(base))
    import sequence
    import table_runs
    sequence.DATA = project / "dataset/scania"
    spec = importlib.util.spec_from_file_location("scania_paper_conditional", table_runs.A_PATH)
    conditional = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conditional)
    evaluators = {"conditional": conditional.evaluate_metrics_dict, "tail": sequence.rnn.evaluate_metrics_dict}
    entries = list(entries)
    for split in sorted({e["split"] for e in entries}):
        if archived:
            prep, records, train = sequence.inputs(split)
            times = train.length_of_study_time_step
            maximum = float(times.max())
            edges = np.percentile(times[train.in_study_repair == 1], np.linspace(0, 100, 51))
            edges[0], edges[-1] = 0., maximum + .001
        for entry in (e for e in entries if e["split"] == split):
            if not archived:
                prep, records, edges, maximum = _saved_run_inputs(entry, sequence.DATA, sequence.hist)
            ds = sequence.hist.ScaniaSurvivalDataset(records, edges, prep, "val", T_max=maximum)
            loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=sequence.hist.transformer_collate_fn_surv)
            state = torch.load(entry["path"], weights_only=True, map_location="cpu", mmap=True)
            model = table_runs.get_net(entry["model"], state).to(device).eval()
            evaluate = evaluators[entry["evaluator"]]
            with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
                measured = evaluate(model, loader, device, "Val-Int")
            values = {label: float(measured[key]) for label, key in zip(
                ("C-index", "IBS", "TD-AUC", "RMSE", "MAE"), table_runs.KEYS)}
            yield entry, values, len(ds), sum(int(v["repair_flag"]) for v in records)
