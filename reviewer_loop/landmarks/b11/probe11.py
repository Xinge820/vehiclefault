"""Training-only grouped folds. Probe which inputs support earlier inspections."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b8'))
import direction as q
from data7 import block,TRAIN,a

GROUPS=dict(clock=np.r_[0:2,186:188],hist=np.r_[2:99],config=np.r_[99:186],
            levels=np.r_[188:230:3],intensity=np.r_[189:230:3],rate=np.r_[190:230:3],
            flags=np.r_[230:258],counters=np.r_[258:274])


def run():
    x,u,e,ids=q.pool()
    age=np.concatenate([block(k)['age'] for k in TRAIN])
    calendar=np.concatenate([np.full(len(block(k)['age']),j) for j,k in enumerate(TRAIN)])
    cars,ix=np.unique(ids,return_inverse=True)
    event=np.bincount(ix,weights=e&(u<=120))>0
    out=[]
    for fold,(learn,test) in enumerate(StratifiedKFold(4,shuffle=True,random_state=42).split(cars,event)):
        use=np.isin(ix,learn)
        mat,g,sd,mean,mass=q.step(x[use].copy(),u[use],e[use])
        names={'base':np.ones(274)}
        for label,js in GROUPS.items():
            z=np.ones(274)
            z[js]=2
            names[label]=z
        for name,keys in [('half_hist',['hist']),('stable',['hist','rate','counters']),
                          ('exposure',['hist','rate','counters','config'])]:
            z=np.ones(274)
            for key in keys:
                z[GROUPS[key]]=0.5
            names[name]=z
        names['relative']=names['stable']*names['intensity']
        # Keep the histogram channel gain for early inspections.
        names['steady']=names['exposure']*names['hist']
        names['steady_intensity']=names['steady']*names['intensity']
        names['balanced']=names['steady']*names['config']
        names['balanced_intensity']=names['balanced']*names['intensity']
        # Fixed block gain targets. In a linear probe this changes the shrinkage, not the information.
        scores=[]
        for gain in names.values():
            reg=np.diag(mass*.15/np.tile(gain,2)**2)
            w=np.linalg.solve(mat+reg,g)/sd
            scores.append(w)
        ranked=x@np.array(scores).T
        for j in range(4):
            idx=np.where(~use&(calendar==j))[0]
            first,comparable=a.matrices(u[idx],e[idx])
            for label,mask in dict(all=u[idx][first]>0,earlier=age[idx][first]<135.2,
                                   late_event=u[idx][first]>80,younger_late=(age[idx][first]<135.2)&(u[idx][first]>80)).items():
                if not mask.any():
                    continue
                for h,key in enumerate(names):
                    s=ranked[idx,h]
                    val=a.credit(s,first[mask],comparable[mask]).sum()/comparable[mask].sum()
                    out.append(dict(fold=fold,calendar=j,subgroup=label,gain=key,C=val))
    frame=pd.DataFrame(out)
    table=frame.pivot(index=['fold','calendar','subgroup'],columns='gain',values='C')
    delta=table.sub(table.base,axis=0)
    table.reset_index().to_csv(HERE/'probe.csv',index=False)
    print(delta.groupby(level=2).mean().T.round(5))
    print(delta.xs('all',level=2).groupby(level=0).mean().T.round(5))


if __name__=='__main__':
    run()
