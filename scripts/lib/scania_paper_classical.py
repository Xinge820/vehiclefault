"""Score Table 8's classical models with the original 205-feature random snapshots."""
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np


def score(entries, project, archive):
    source = Path(archive) / 'baseline/scania/classical/snapshot'
    sys.path.insert(0, str(source))
    snapshots = importlib.import_module('快照')
    snapshots.ROOT = Path(project)
    replay = importlib.import_module('复测')
    with TemporaryDirectory(prefix='scania-paper-snapshots-') as directory:
        cache = Path(directory)
        snapshots.snapshots(cache)
        for entry in entries:
            seed = entry['seed']
            with np.load(cache / f'{seed}_train.npz') as train, np.load(cache / f'{seed}_val.npz') as val:
                result = replay.classical(entry['model'], entry['path'], seed, train, val)
                yield entry, result['随机快照'], len(val['e']), int(val['e'].sum())
