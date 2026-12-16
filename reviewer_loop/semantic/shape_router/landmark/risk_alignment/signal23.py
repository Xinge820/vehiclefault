"""How did the trained modulation alter risk ordering on the very same pairs?"""
from base23 import *


def main(before=False):
    data=sc.s.cohorts()
    rows=[]
    candidates=[('FiLM',ROOT.parent/'modulation')]
    if not before:candidates.append(('RankFiLM',ROOT))
    for arm,root in candidates:
        for i in SEEDS:
            for k in KEYS[1:]:
                d=data[k]
                mask=old('Anchor',i,k,d)[1]==1
                with np.load(root/f'fixed/{arm}/run{i}/{k}.npz') as q:
                    for key in ['age','id']:np.testing.assert_array_equal(q[key],d[key])
                    def risk(a):
                        return sc.predictions(q[a].astype(float)[:,None],np.zeros(len(mask),int),d)[0][mask]
                    full,base,swap=map(risk,['Original','Off','ModSwap'])
                ix,pairs=sc.masks(d['n'][mask],d['age'][mask],d['u'][mask],d['event'][mask])
                for name,g in zip(sc.NAMES,pairs):
                    if name not in ('within_m','within_l','mid_first','long_first'):continue
                    def score(v):return sc.s.a.credit(v,ix,g)[g]
                    change=score(full)-score(base)
                    rows.append(dict(arm=arm,seed=i,schedule=k,metric=name,pairs=g.sum(),
                        full=score(full).mean(),off=score(base).mean(),swap=score(swap).mean(),
                        effect_alone=score(full-base).mean(),gain=change.clip(0).mean(),
                        harm=(-change).clip(0).mean()))
    t=pd.DataFrame(rows)
    print(t.groupby(['arm','metric']).mean(numeric_only=True).round(6).to_string())
    if not before:t.to_csv(OUT/'signal.csv',index=False)


if __name__=='__main__':main('--before' in sys.argv)
