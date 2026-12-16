"""Generate Scania neural forecasts at the last observed reading for each common vehicle."""
from functools import lru_cache
import importlib.util
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


@lru_cache(maxsize=1)
def _raw_rows(data, ids):
    labels = pd.read_csv(data / 'train_tte.csv')
    specs = pd.read_csv(data / 'train_specifications.csv')
    chunks = pd.read_csv(data / 'train_operational_readouts.csv', chunksize=100_000)
    readings = pd.concat([c.loc[c.vehicle_id.isin(ids)] for c in chunks], ignore_index=True)
    if set(readings.vehicle_id) != set(ids):
        raise ValueError('Some common vehicles have no observations')
    return readings, specs.loc[specs.vehicle_id.isin(ids)], labels.loc[labels.vehicle_id.isin(ids)]


def _records(prep, project, ids, landmarks=None):
    readings, specs, labels = _raw_rows(project / 'dataset/scania', ids)
    if landmarks is not None:
        stops = pd.Series([idx for idx, _ in landmarks], index=ids)
        readings = readings.sort_values(['vehicle_id', 'time_step'], kind='stable')
        ordinal = readings.groupby('vehicle_id', sort=False).cumcount()
        readings = readings.loc[ordinal <= readings.vehicle_id.map(stops)]
        counts = readings.groupby('vehicle_id').size().reindex(ids)
        np.testing.assert_array_equal(counts, stops + 1)
        ends = readings.groupby('vehicle_id').time_step.last().reindex(ids)
        np.testing.assert_allclose(ends, [time for _, time in landmarks], rtol=0, atol=1e-4)
    records = prep.build_vehicle_sequences(readings, specs, labels, mode='train')
    if tuple(int(r['vid']) for r in records) != ids:
        raise ValueError('Vehicle IDs or order differ after preprocessing')
    last = readings.groupby('vehicle_id').time_step.max().reindex(ids)
    np.testing.assert_allclose([r['time_raw'][-1] for r in records], last.values, atol=1e-5)
    return records


@lru_cache(maxsize=1)
def _baseline_dataset(prep_file, split, project, ids, landmarks):
    import sequence as seq

    state = torch.load(prep_file, weights_only=False, map_location='cpu')
    prep = seq.hist.ScaniaTransformerPreprocessor(patch_len=4, stride=4, max_patches=32)
    if 'diff_scaler' in state:
        prep.diff_scaler = state['diff_scaler']
    else:
        prep.diff_scaler.mean_ = state['diff_scaler_mean']
        prep.diff_scaler.scale_ = state['diff_scaler_scale']
    prep.spec_vocab = state['spec_vocab']
    prep.spec_num_classes = {k: len(v) for k, v in prep.spec_vocab.items()}
    prep.is_fitted = True
    edges = np.asarray(state['bin_edges'])
    maximum = float(state['T_max'])
    if 'diff_scaler' not in state and split != 42:
        # The historical bundle has a single scaler but split-specific time grids.
        from sklearn.model_selection import train_test_split
        labels = pd.read_csv(project / 'dataset/scania/train_tte.csv')
        train, _ = train_test_split(list(set(labels.vehicle_id)), test_size=.2, random_state=split)
        train = labels.loc[labels.vehicle_id.isin(train)]
        failure_times = train.loc[train.in_study_repair == 1, 'length_of_study_time_step']
        edges = np.percentile(failure_times, np.linspace(0, 100, len(edges)))
        maximum = float(train.length_of_study_time_step.max())
        edges[0], edges[-1] = 0, maximum + .001
    records = _records(prep, project, ids, landmarks)
    ds = seq.hist.ScaniaSurvivalDataset(records, edges, prep, mode='val', T_max=maximum)
    return ds, edges


@torch.inference_mode()
def predict(entry, ids, base, archive, project, device, *, landmarks=None):
    """Return {vehicle_id: (expected absolute life, survival at upper bin edges)}, plus all edges."""
    ids = tuple(sorted(map(int, ids)))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Common evaluation needs nonempty, unique vehicle IDs')
    primary = entry['model'] == '提出方法'
    if primary:
        spec = importlib.util.spec_from_file_location('scania_common_downstream', archive / 'scania/seed42/downstream.py')
        downstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(downstream)
        downstream.ROOT = project
        downstream.HERE = entry['path'].parent
        downstream.evaluation.set_seed(entry['seed'])
        prep, edges = downstream.load_preprocessor(entry['seed'])
        records = _records(prep, project, ids, landmarks)
        ds = downstream.evaluation.ScaniaInternalSurvDataset(records, edges[-1], prep, 0., edges)
        collate = downstream.evaluation.collate_internal_surv
        model = downstream.load_model(device, entry['seed'])
    else:
        sys.path.insert(0, str(base))
        import sequence as seq
        import table_runs
        ds, edges = _baseline_dataset(entry['prep'], entry['split'], project, ids, landmarks)
        collate = seq.hist.transformer_collate_fn_surv
        state = torch.load(entry['path'], map_location='cpu', mmap=True, weights_only=True)
        model = table_runs.get_net(entry['model'], state).to(device).eval()

    if len(ds) != len(ids):
        raise ValueError('Expected exactly one last-observation sequence per vehicle')
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
    centers = torch.as_tensor((edges[:-1] + edges[1:]) / 2, device=device, dtype=torch.float32)
    predictions = {}
    for batch in loader:
        x, mask = (tensor.to(device) for tensor in batch[:2])
        batch_ids = ids[len(predictions):len(predictions) + len(x)]
        if not primary and tuple(batch[4].tolist()) != batch_ids:
            raise ValueError('Temporal dataset returned different vehicle IDs')
        output = model(x, padding_mask=mask, raw_x=x) if primary else model(x, padding_mask=mask)
        logits = output['hazard_logits']
        if landmarks is not None and not primary:
            # Preserve each archived decoder (tail mass or normalized in-grid mass).
            log_survival = torch.cumsum(-torch.nn.functional.softplus(logits), dim=1)
            survival = log_survival.exp()
            log_previous = torch.cat([torch.zeros_like(logits[:, :1]), log_survival[:, :-1]], dim=1)
            mass = (log_previous - torch.nn.functional.softplus(-logits)).exp()
            if entry['evaluator'] == 'tail':
                life = (mass * centers).sum(1) + survival[:, -1] * ds.T_max
            elif entry['evaluator'] == 'conditional':
                mass = mass / (mass.sum(1, keepdim=True) + 1e-8)
                life = (mass * centers).sum(1)
            else:
                raise ValueError(f"Unknown temporal decoder: {entry['evaluator']}")
        else:
            hazard = logits.sigmoid().clamp(1e-7, 1 - 1e-7)
            survival = torch.cumprod(1 - hazard, dim=1)
            previous = torch.cat([torch.ones_like(survival[:, :1]), survival[:, :-1]], dim=1)
            mass = hazard * previous
            mass = mass / (mass.sum(1, keepdim=True) + 1e-8)
            life = (mass * centers).sum(1)
        life = life.cpu().numpy()
        curves = survival.cpu().numpy()
        for vid, lifetime, curve in zip(batch_ids, life, curves):
            predictions[vid] = (float(lifetime), curve)
    return predictions, np.asarray(edges)


def random_rul(entries, project, archive, cohort, device):
    """Predict remaining life from each vehicle's shared observed prefix, in cohort order."""
    ordered = cohort.sort_index()
    ids = tuple(ordered.index.astype(int))
    landmarks = tuple(zip(ordered['idx'].astype(int), ordered['last'].astype(float)))
    result = {}
    for entry in entries:
        forecasts, _ = predict(entry, ids, archive/'baseline/scania', archive, project, device,
                               landmarks=landmarks)
        life = np.asarray([forecasts[vid][0] for vid in cohort.index])
        result[entry['model']] = np.maximum(life - cohort['last'].to_numpy(), 0.0)
    return result
