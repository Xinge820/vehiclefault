"""Prepare the archived ASOC Setting I inputs, never the revision's new landmarks."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARCH = Path(os.getenv('SGS_ARCH', '/mnt/e/FailreDetect-V2'))
FORM = ARCH/'result/unified_architecture_ablation_formal'
CACHE = Path(os.getenv('R207_DATA', '/tmp/vehicle-r207-setting1'))
PRIVATE = HERE/'private'
SEEDS = (1, 2, 42)
GROUPS = {'train': ('train_vids', 16485, 1590),
          'selection': ('selection_val_vids', 3532, 341),
          'test': ('survival_test_vids', 3533, 341)}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state(i):
    return torch.load(FORM/f'preproc/full/seed_{i}.pt', map_location='cpu', weights_only=False)


def build():
    import pandas as pd
    sys.path.insert(0, str(ARCH))
    import eval4downstream as ev
    args = json.loads((FORM/'experiment_manifest.json').read_text())['arguments']
    st = state(1)
    for seed in SEEDS:
        other = state(seed)
        for k in ['bin_edges', *[g[0] for g in GROUPS.values()]]:
            np.testing.assert_array_equal(st[k], other[k])
        for k in ['scale_', 'mean_']:
            np.testing.assert_array_equal(getattr(st['diff_scaler'], k), getattr(other['diff_scaler'], k))
        assert st['spec_vocab'] == other['spec_vocab']
    edges = st['bin_edges']
    pre = ev.ScaniaTransformerPreprocessor(patch_len=4, stride=4, max_patches=64)
    pre.diff_scaler = st['diff_scaler']
    pre.spec_vocab = st['spec_vocab']
    pre.spec_num_classes = {k: len(v) for k, v in pre.spec_vocab.items()}
    pre.is_fitted = True
    labels = pd.read_csv(args['train_tte'])
    raw = pd.read_csv(args['train_oper'])
    last = raw.groupby('vehicle_id').time_step.max()
    items = pre.build_vehicle_sequences(raw, pd.read_csv(args['train_spec']), labels, mode='train')
    del raw
    labels = labels.set_index('vehicle_id')
    tr = labels.loc[list(st['train_vids'])]
    bins = np.percentile(tr.length_of_study_time_step[tr.in_study_repair == 1], np.linspace(0, 100, 51))
    bins[0], bins[-1] = 0., tr.length_of_study_time_step.max()+.001
    np.testing.assert_allclose(bins, edges, atol=1e-9, rtol=0)
    CACHE.mkdir(parents=True, exist_ok=True)
    seen = set()
    for key, (field, n, hits) in GROUPS.items():
        ids = set(st[field])
        assert len(ids) == n and seen.isdisjoint(ids)
        seen.update(ids)
        group = [v for v in items if v['vid'] in ids]
        vids = np.array([v['vid'] for v in group])
        assert set(vids) == ids and len(vids) == n
        ds = ev.ScaniaInternalSurvDataset(group, edges[-1], pre, 0., edges)
        x = np.lib.format.open_memmap(CACHE/f'{key}.npy', mode='w+', dtype=np.float32,
                                      shape=(n, 64, 204, 4))
        for j, row in enumerate(ds.items):
            x[j] = row[0].numpy()
        x.flush()
        arrays = [torch.stack(block).numpy() for block in list(zip(*ds.items))[1:]]
        d = dict(zip(['mask', 'bin', 'event', 'time', 'last'], arrays))
        assert d['event'].sum() == hits
        np.testing.assert_array_equal(d['event'], labels.loc[vids].in_study_repair)
        np.testing.assert_array_equal(d['time'], labels.loc[vids].length_of_study_time_step.astype('f'))
        np.testing.assert_array_equal(d['last'], last.loc[vids].astype('f'))
        np.savez(CACHE/f'{key}.npz', id=vids, edges=edges, **d)
        print(key, n, hits, digest(vids.astype('<i8')), flush=True)
        del x, ds
    assert seen == set(labels.index)


if __name__ == '__main__':
    build()
