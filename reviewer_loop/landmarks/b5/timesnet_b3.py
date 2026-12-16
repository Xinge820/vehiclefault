"""Train a standalone TimesNet survival model on the same rotating B3 prefixes."""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import time
import random
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'b3'))
import fit_rotate as rot
from neural import validation_periods

NAME = 'TimesNet'
SEEDS = (42, 1, 2)


def cohort(data, split):
    tr = rot.base.cohort(data, split, NAME)
    mask = tr[1].bool().cpu().numpy()
    np.testing.assert_array_equal(mask, data[split + '_valid'])
    assert np.isfinite(data[split + '_x']).all()
    return tr


def datasets():
    data, sha = rot.load_data(False)
    digest = hashlib.sha256(bytes.fromhex(sha))
    calendars = []
    for j in range(4):
        if j:
            path = rot.ROOT / 'calendar' / f'fold{j}.npz'
            digest.update(path.read_bytes())
            with np.load(path) as file:
                d = dict(file)
        else:
            d = data
        ids = d['train_id']
        assert len(set(ids)) == len(ids) and set(ids).isdisjoint(data['val_id'])
        calendars.append((cohort(d, 'train'), torch.as_tensor(d['train_event'], device='cuda', dtype=torch.bool)))
    return data, calendars, digest.hexdigest()


def model(width):
    return rot.base.model_for(NAME, width).cuda()


@torch.no_grad()
def predict(net, train, va, offset):
    net.eval()
    with validation_periods(net, train, NAME) as periods:
        logits = [rot.base.forward(net, NAME, x, m, offset)[1]
                  for x, m in zip(va[0].split(rot.base.BATCH), va[1].split(rot.base.BATCH))]
    S = torch.nn.functional.logsigmoid(-torch.cat(logits).double()).cumsum(1).exp().cpu().numpy()
    assert S.shape == (len(va[0]), 10) and np.isfinite(S).all() and (np.diff(S, axis=1) <= 0).all()
    return S, [p.tolist() for p in periods]


def run(data, calendars, sha, seed):
    control = rot.HERE / 'fits/H120' / f'run{seed}'
    ref = json.loads((control / 'verified.json').read_text())
    assert ref['data_sha256'] == sha and ref['seed'] == seed
    root = HERE / NAME / f'run{seed}'
    marker = root / 'verified.json'
    va = cohort(data, 'val')
    tr, event = calendars[0]
    width = tr[0].shape[-1]
    grid = rot.grid_for(data['train_u'], data['train_event'], 'H120')
    edges = torch.as_tensor(grid, device='cuda', dtype=torch.float32)
    duration = tr[4]
    hit = (torch.searchsorted(edges, duration.contiguous())[:, None] ==
           torch.arange(len(edges), device='cuda')) & event[:, None]
    known = (duration[:, None] >= edges) & ~hit
    offset = ((hit.sum(0) + .5) / (known.sum(0) + .5)).log()
    ref_offset = torch.load(control / 'model.pt', map_location='cpu', weights_only=True)['offset']
    torch.testing.assert_close(offset.cpu(), ref_offset, atol=0, rtol=0)
    if marker.is_file():
        meta = json.loads(marker.read_text())
        assert meta['data_sha256'] == sha and meta['seed'] == seed
    else:
        root.mkdir(exist_ok=False, parents=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        net = model(width)
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
        order_gen = torch.Generator(device='cuda').manual_seed(seed)
        meta = dict(seed=seed, data_sha256=sha, training_n=[], orders=[], history=[],
                    nparams=sum(p.numel() for p in params))
        best = -1.
        for epoch in range(1, 13):
            start = time.monotonic()
            current, event = calendars[(epoch - 1) % 4]
            net.train()
            order = torch.randperm(len(event), device='cuda', generator=order_gen)
            meta['orders'].append(rot.digest([order]))
            meta['training_n'].append(len(event))
            if epoch <= len(ref['orders']):
                assert meta['orders'][-1] == ref['orders'][epoch-1]
                assert len(event) == ref['training_n'][epoch-1]
            for idx in order.split(rot.base.BATCH):
                opt.zero_grad(set_to_none=True)
                _, z = rot.base.forward(net, NAME, current[0][idx], current[1][idx], offset)
                loss = rot.horizon_loss(z, current[4][idx], event[idx], edges).objective()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
            S, periods = predict(net, tr, va, offset)
            c = rot.score(S, data['val_u'], data['val_event'], grid, 'H120')
            meta['history'].append(c)
            print(NAME, seed, 'epoch', epoch, 'C120', round(c, 6), 'sec', round(time.monotonic()-start, 1), flush=True)
            if c > best:
                best = c
                meta.update(epoch=epoch, best=c)
                torch.save(dict(state=net.state_dict(), offset=offset.cpu(), epoch=epoch,
                                periods=periods, width=width, seed=seed), root / 'model.pt')
                np.savez(root / 'val.npz', id=data['val_id'], age=data['val_age'], S=S)
            if epoch >= 6 and epoch - meta['epoch'] >= 3:
                break
        del net, opt, params
    ck = torch.load(root / 'model.pt', map_location='cpu', weights_only=True)
    assert ck['seed'] == seed and ck['epoch'] == meta['epoch'] == np.argmax(meta['history']) + 1
    torch.testing.assert_close(ck['offset'], offset.cpu(), atol=0, rtol=0)
    net = model(ck['width'])
    net.load_state_dict(ck['state'], strict=True)
    dest = HERE / 'predictions' / NAME / f'run{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ('plan', 'shift1', 'shift2', 'shift3'):
        if key == 'plan':
            d = data
        else:
            with np.load(HERE.parent / 'b4' / (key + '.npz')) as f:
                d = dict(f)
        block = cohort(d, 'val')
        S, periods = predict(net, tr, block, offset)
        assert periods == ck['periods']
        with np.load(dest.parents[1] / 'B3' / dest.name / (key + '.npz')) as paired:
            for name in ('id', 'age'):
                np.testing.assert_array_equal(d['val_' + name], paired[name])
        if key == 'plan':
            with np.load(root / 'val.npz') as saved:
                np.testing.assert_allclose(S, saved['S'], atol=1e-6, rtol=1e-6)
                meta['replay_max'] = float(np.max(abs(S-saved['S'])))
            solo, _ = predict(net, tr, tuple(t[:1] for t in block), offset)
            np.testing.assert_allclose(solo, S[:1], atol=2e-6, rtol=2e-6)
            meta['solo_max'] = float(np.max(abs(solo-S[:1])))
        target = dest / (key + '.npz')
        if target.exists():
            with np.load(target) as old:
                np.testing.assert_array_equal(old['id'], d['val_id'])
                np.testing.assert_array_equal(old['age'], d['val_age'])
                np.testing.assert_allclose(old['S'], S, atol=1e-6, rtol=1e-6)
        else:
            np.savez(target, id=d['val_id'], age=d['val_age'], S=S)
        rows.append(dict(arm=NAME, seed=seed, schedule=key, n=len(S), epoch=meta['epoch'],
                         epochs_run=len(meta['history']), nparams=meta['nparams'],
                         replay_max=meta['replay_max'] if key=='plan' else None,
                         solo_max=meta['solo_max'] if key=='plan' else None))
    marker.write_text(json.dumps(meta, indent=2))
    print('PASS', NAME, seed, 'best epoch', meta['epoch'], 'C120', meta['best'], flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    data, calendars, sha = datasets()
    rows = []
    for seed in args.seeds:
        rows.extend(run(data, calendars, sha, seed))
        if tuple(args.seeds) == SEEDS:
            pd.DataFrame(rows).to_csv(HERE / 'replay_timesnet.csv', index=False)
