"""B18 paired scoring with nine simultaneous primary contrasts."""
from base23 import *
from score18 import masks, NAMES, simultaneous, interval
from collections import defaultdict
import audit19
import time
s=sc.s
REF=['Times9','Anchor','Plain','FiLM']
MODELS=REF+ARMS
native=prev.path


def path(arm,i):
    if arm=='FiLM':return ROOT.parent/f'modulation/runs/FiLM/run{i}'
    return ROOT/f'runs/{arm}/run{i}' if arm in ARMS else native(arm,i)


def load(arm,i,k,d):
    return prev.load(arm,i,k,d)


def predict(arm,i,k,d):
    if arm=='Times9':return s.curves(arm,i,k,d)
    z,r=load(arm,i,k,d)
    return sc.predictions(z,r,d)


def summarize():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rows,detail,counts=[],[],[]
    store=defaultdict(list)
    for i in SEEDS:
        for k in KEYS[1:]:
            d=data[k]
            r=load('Anchor',i,k,d)[1]
            m=r==1
            ix,groups=masks(d['n'][m],d['age'][m],d['u'][m],d['event'][m])
            weights=w[k][:,m].copy()
            def total(a):
                return ((weights@a.T.astype('f'))*weights[:,ix]).sum(1,dtype=float)
            den=[total(g) for g in groups]
            for name,g in zip(NAMES,groups):
                counts.append(dict(seed=i,schedule=k,subset=name,pairs=g.sum(),
                    earlier=g.any(1).sum(),comparators=g.any(0).sum()))
            for arm in MODELS:
                pred=predict(arm,i,k,d)
                for group,mask in [('all',r>=0),('E1',m),('long',m&(d['n']>=25))]:
                    v,draw=s.values(d,mask,pred,w[k])
                    rows.append(dict(seed=i,schedule=k,arm=arm,group=group,**dict(zip(s.COLS,v))))
                    for j,name in enumerate(s.COLS):
                        store[arm,group,name].append(np.r_[v[j],draw[j]])
                risk=pred[0][m]
                row=dict(seed=i,schedule=k,arm=arm)
                for name,g,h in zip(NAMES,groups,den):
                    c=s.a.credit(risk,ix,g)
                    row[name]=c.sum()/g.sum() if g.any() else np.nan
                    q=np.divide(total(c),h,out=np.full(len(h),np.nan),where=h>0)
                    store[arm,'E1',name].append(np.r_[row[name],q])
                detail.append(row)
        pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
        pd.DataFrame(detail).to_csv(OUT/'cross.csv',index=False)
        pd.DataFrame(counts).to_csv(OUT/'pairs.csv',index=False)
        print('Scored',i,flush=True)
    rows=[]
    primary=[]
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    for arm in ARMS:
        for ref in REF+ARMS[:ARMS.index(arm)]:
            for group in ['all','E1','long']:
                for name in list(s.COLS)+(NAMES if group=='E1' else []):
                    def get(a):return np.stack(store[a,group,name]).reshape(6,3,-1).mean(1)
                    a,b0=get(arm),get(ref)
                    delta=a-b0
                    valid=np.isfinite(delta[:,1:]).all(0)
                    pts=delta[:,0]
                    high=name not in ['IBS','event_RMSE']
                    if not valid.any() or not np.isfinite(pts).all():continue
                    stats,fixed=interval(pts,delta[:,1:][:,valid],freq[valid])
                    row=dict(arm=arm,control=ref,group=group,metric=name,model=a[:,0].mean(),baseline=b0[:,0].mean(),
                             wins=(pts>0 if high else pts<0).sum(),draws=valid.sum(),**stats)
                    rows.append(row)
                    if group=='all' and name==s.COLS[0]:
                        primary.append((row,fixed))
    assert len(primary)==9
    simultaneous(primary,'main9')
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'paired.csv',index=False)
    # Is the training effect larger when conditional modulation is available?
    contrasts=[]
    for arm,group,name in store:
        if arm!='RankFiLM':continue
        def matrix(a):return np.stack(store[a,group,name]).reshape(6,3,-1).mean(1)
        diff=(matrix('RankFiLM')-matrix('FiLM'))-(matrix('Rank')-matrix('Plain'))
        valid=np.isfinite(diff[:,1:]).all(0)
        if not valid.any() or not np.isfinite(diff[:,0]).all():continue
        stats,_=interval(diff[:,0],diff[:,1:][:,valid],freq[valid])
        contrasts.append(dict(group=group,metric=name,draws=valid.sum(),**stats))
    pd.DataFrame(contrasts).to_csv(OUT/'interaction.csv',index=False)


def run(wait=False):
    for i in SEEDS:
        for arm in ARMS:
            if wait:
                for _ in range(420):
                    if (path(arm,i)/'verified.json').exists():break
                    time.sleep(1)
            check=lambda a:json.loads((path(a,i)/'verified.json').read_text())
            for key in ('initial','orders','sha','source','weight'):
                assert check(arm)[key]==check('Plain')[key]
    exposure=pd.concat([pd.read_csv(path(a,i)/'exposure.csv') for i in SEEDS for a in ARMS])
    exposure.to_csv(OUT/'exposure.csv',index=False)
    with patch.multiple(prev,OUT=OUT,ARMS=['Plain','FiLM',*ARMS],path=path):
        prev.collect()
        with patch.object(audit19,'REF',REF):
            audit19.assess(ARMS,load,OUT)
        summarize()


if __name__=='__main__':
    run('--wait' in sys.argv)
