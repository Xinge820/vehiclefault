"""Separate follow-up experiment. The initial parameter hash must change."""
from base25 import *
import bypass25
import audit19
import time

DEST=OUT/'center'
native=prev.path


def path(arm,i):
    return ROOT/f'runs/Center/run{i}' if arm=='Center' else native(arm,i)


def run(wait):
    DEST.mkdir(exist_ok=True)
    records,updates,init,cm=[],[],[],[]
    for i in SEEDS:
        folder=path('Center',i)
        if wait:
            for _ in range(900):
                if (folder/'verified.json').exists():break
                time.sleep(1)
        read=lambda a:json.loads((path(a,i)/'verified.json').read_text())
        row,plain=read('Center'),read('Plain')
        assert row['initial']!=row['anchor']==plain['initial']
        for key in ['sha','source','orders','seed','steps','weight']:assert row[key]==plain[key]
        records.append(row)
        updates.append(pd.read_csv(folder/'updates.csv'))
        init.append(pd.read_csv(folder/'initial.csv'))
        for k in KEYS[1:]:
            with np.load(folder/(k+'.npz')) as q,np.load(folder/f'initial_{k}.npz') as original:
                for j in ['age','id','target']:np.testing.assert_array_equal(q[j],original[j])
                for expert in range(3):
                    for ref in range(3):
                        m=q['router']==expert
                        cm.append(dict(seed=i,schedule=k,expert=expert,reference=ref,
                            from_anchor=(m&(original['router']==ref)).sum(),
                            from_teacher=(m&(q['target']==ref)).sum()))
    for name,t in [('verified',pd.DataFrame(records)),('updates',pd.concat(updates)),
                   ('initial',pd.concat(init)),('routes',pd.DataFrame(cm))]:
        t.to_csv(DEST/(name+'.csv'),index=False)
    ref=['Times9','Anchor','Plain']
    with patch.multiple(prev,ARMS=['Plain','Center'],path=path):
        with patch.multiple(sc,load=prev.load,OUT=DEST,ARMS=['Center'],MAIN='Center',REF=ref,MODELS=ref+['Center']):
            sc.summarize()
        with patch.object(audit19,'REF',ref):
            audit19.assess(['Center'],prev.load,DEST)
    with patch.multiple(bypass25,OUT=DEST,STAGES=['Anchor','Plain','Center'],ARMS=['Center'],
                        CONTRASTS=[('Plain','Anchor'),('Center','Plain')]):
        bypass25.main(False)


if __name__=='__main__':run('--wait' in sys.argv)
