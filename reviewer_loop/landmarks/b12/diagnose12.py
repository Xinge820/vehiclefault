"""Prior interventions, fixed checkpoint, no further fitting or model choice by schedule."""
from context12 import *
import pandas as pd


def run():
    rows=[]
    for k,d in s.cohorts().items():
        for seed in SEEDS:
            for arm in ('Times9','Coord','Stable','Reverse'):
                risk=read(arm,seed,k,d)[0]
                counts,scores=conditional(d,risk)
                for j in range(9):
                    rows.append(dict(schedule=k,arm=arm,seed=seed,first=j//3,other=j%3,
                                     pairs=counts[j],C=scores[j]))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'previous.csv',index=False)
    t=df[(df.schedule!='plan')&(df['first']==1)].groupby(['schedule','other','arm']).C.mean().unstack()
    print(t.round(6))
    print(t.groupby(level=1).mean().round(6))


if __name__=='__main__':
    run()
