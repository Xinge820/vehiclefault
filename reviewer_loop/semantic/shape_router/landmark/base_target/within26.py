"""Exploratory follow-up. Project the auxiliary correlation off count indicators."""
from base26 import *
import train26
FOLLOW=ROOT.parent/'base_within'
FOLLOW.mkdir(exist_ok=True)


def residual(x,n):
    masks=(n[:,None]==n[None,:]).float()
    return x-(masks@x)/masks.sum(1)


def within(z,level_and_count):
    y,n=level_and_count.unbind(1)
    return .05*(1-torch.nn.functional.cosine_similarity(
        residual(z.float().mean(1),n),residual(y,n),dim=0))


def run():
    model,rows,ctx,weight,sha=prepare()
    levels=train26.targets26(rows)
    pairs={k:torch.stack([y,rows[k]['dense'][1].sum(1).float()],1) for k,y in levels.items()}
    # Use distinct run directories and the same Center reference hashes.
    with patch.multiple(train26,penalty=within,ROOT=FOLLOW):
        for i in SEEDS:
            train26.train(model,rows,ctx,weight,sha,i,'Shared',pairs)


if __name__=='__main__':run()
