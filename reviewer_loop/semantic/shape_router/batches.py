"""Keep the shape channels aligned with the B9 roster, outside its 274 channels."""
import numpy as np
import torch

from .history import ShapeTeacher, history
from .adapter import forward


def prepare(readouts, rows, mode='parts'):
    """Fit on train0 once. Supply only development schedules to this helper."""
    def extract(row):
        return history(readouts, row['id'], row['age'])

    tr = extract(rows['train0'])
    teacher = ShapeTeacher().fit(tr)
    cache = {}
    for name, row in rows.items():
        data = tr if name == 'train0' else extract(row)
        ctx, target = teacher.transform(data, mode)
        patches, mask = row['patch']
        if len(patches) != len(ctx) or len(mask) != len(ctx):
            raise ValueError(f'{name}: roster does not match the patch count')
        cache[name] = dict(ids=data.ids, age=data.age, context=torch.from_numpy(ctx).to(patches.device),
                           target=torch.from_numpy(target).to(patches.device))
    return teacher, cache


def aligned(row, entry):
    """Check once per schedule before indexing batches or evaluating."""
    if not np.array_equal(row['id'], entry['ids']) or not np.array_equal(row['age'], entry['age']):
        raise ValueError('Shape cache does not match vehicle IDs and inspection ages')
    return entry['context'], entry['target']


@torch.no_grad()
def evaluate(net, row, entry, offset, batch_size=128):
    """Return survival, actual dispatch and history-only reference classes."""
    net.eval()
    ctx, target = aligned(row, entry)
    patches, mask = row['patch']
    survival, routes = [], []
    for start in range(0, len(ctx), batch_size):
        ix = slice(start, start + batch_size)
        out, logits = forward(net, patches[ix], mask[ix], offset, ctx[ix])
        survival.append(torch.nn.functional.logsigmoid(-logits.double()).cumsum(1).exp())
        routes.append(out['top1'])
    return torch.cat(survival).cpu().numpy(), dict(
        router=torch.cat(routes).cpu().numpy(), teacher=target.cpu().numpy())
