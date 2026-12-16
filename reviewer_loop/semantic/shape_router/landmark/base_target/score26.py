"""Paired 7-contrast family, vehicle-only and joint vehicle/seed uncertainty."""
from base26 import *
sys.path.insert(0,str(ROOT.parent/'modulation'))
import score22
from score22 import audit19,s,interval,simultaneous
import time

TIMES=['TimesPlain','TimesAux']
REF=['Times9','TimesAux','Center']
DESCRIPTIVE=['Anchor','TimesPlain']
native=prev.path


def path(arm,i):
    if arm=='Center':return ROOT.parent/f'base_rate/runs/Center/run{i}'
    if arm in ARMS+TIMES:return ROOT/f'runs/{arm}/run{i}'
    return native(arm,i)


def predict(arm,i,k,d):
    if arm=='Times9':return s.curves(arm,i,k,d)
    if arm in TIMES:
        with np.load(path(arm,i)/(k+'.npz')) as f:
            for j in ['age','id']:np.testing.assert_array_equal(f[j],d[j])
            _,mu,S=s.a.areas(f['S'],s.a.END)
        ibs=s.a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2,s.a.END,axis=1)/108
        return -mu,1-S[:,-1],ibs
    return sc.predictions(*prev.load(arm,i,k,d),d)


def paired(points,draws,freq):
    stats,fixed=interval(points,draws,freq)
    joint=(draws.T*freq).sum(1)
    np.testing.assert_allclose(np.quantile(joint,[.025,.975]),[stats['joint_low'],stats['joint_high']])
    return stats,(fixed,joint)


def both(primary,tag):
    for j,label in enumerate([tag,'both7']):
        simultaneous([(row,draws[j]) for row,draws in primary],label)


def run(wait):
    records,terms=[],[]
    for i in SEEDS:
        check=lambda a:json.loads((path(a,i)/'verified.json').read_text())
        for arm in ARMS+TIMES:
            if wait:
                for _ in range(600):
                    if (path(arm,i)/'verified.json').exists():break
                    time.sleep(1)
            info=check(arm)
            assert all(info[k]==check('Center')[k] for k in ['orders','sha','weight','steps'])
            ref=check('Center' if arm in ARMS else 'TimesPlain')
            assert all(info[k]==ref[k] for k in ['initial','source'])
            terms.append(pd.read_csv(path(arm,i)/'terms.csv'))
            if arm in TIMES:records.append(info)
    pd.DataFrame(records).to_csv(OUT/'times.csv',index=False)
    pd.concat(terms).to_csv(OUT/'terms.csv',index=False)
    with patch.multiple(prev,OUT=OUT,ARMS=['Plain','Center',*ARMS],path=path):
        prev.collect()
        with patch.multiple(score22,OUT=OUT,ARMS=ARMS,REF=REF,MODELS=REF+DESCRIPTIVE+ARMS,
                            predict=predict,interval=paired,simultaneous=both):
            score22.summarize()
        with patch.object(audit19,'REF',REF+DESCRIPTIVE),patch.object(sc,'predict',predict):
            audit19.assess(ARMS,prev.load,OUT)


if __name__=='__main__':run('--wait' in sys.argv)
