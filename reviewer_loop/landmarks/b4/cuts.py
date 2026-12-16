"""R5.4a. Separate planned inspections, observable inputs and subsequent outcomes."""
from pathlib import Path
import sys,joblib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
B2=ROOT.parent/'b2'
sys.path[:0]=[str(B2),str(ROOT.parent)]
from prepare_b2 import draw,sm,build_inputs as b
K='vehicle_id'
T='time_step'
H=120
SHIFTS=(0,188,376,563)

def schedule(ids,j=0):
    plan=draw(ids,60,210)
    return ((np.rint(5*(plan-60)).astype(int)+SHIFTS[j])%751+300)/5

def available(rows,plan,active,delay=0):
    """active is the current registry flag. No event label or future duration."""
    assert plan.index.is_unique and active.index.equals(plan.index)
    # The 0.2-grid is exact in ticks. Subtraction in binary can exclude an equal readout.
    tick=np.rint(plan*5).astype('int64')
    np.testing.assert_allclose(tick/5,plan,rtol=0,atol=1e-9)
    cutoff=(tick-5*delay)/5
    shown=sm.prefix(rows[[K,T]],cutoff)
    stat=shown.groupby(K)[T].agg(n='size',last='max')
    tab=pd.DataFrame({'age':plan,'cutoff':cutoff,'active':active}).join(stat)
    tab['n']=tab.n.fillna(0).astype(int)
    tab['eligible']=tab.active&(tab.n>=4)
    return tab

def attach(x,y):
    f=x.loc[x.eligible].join(y[['Y','event']]).copy()
    f['U']=(f.Y-f.age).round(6)
    f['lag']=(f.age-f['last']).round(6)
    f['from_reading']=(f.Y-f['last']).round(6)
    f['observed']=f.U.clip(upper=H)
    f['hit']=f.event.eq(1)&(f.U<=H)
    assert (f.U>0).all() and (f['last']<=f.cutoff).all() and (f['last']<f.Y).all()
    np.testing.assert_allclose(f.U+f.lag,f.from_reading)
    return f

def make(rows,plan,y,delay=0):
    active=y.Y>plan
    tab=available(rows,plan,active,delay)
    alt=y.copy()
    alt.loc[active,'Y']=plan.loc[active]+123.4
    alt.loc[active,'event']=1-y.loc[active,'event']
    pd.testing.assert_frame_equal(tab,available(rows,plan,alt.Y>plan,delay))
    f=attach(tab,y)
    other=attach(tab,alt)
    pd.testing.assert_frame_equal(f[['age','cutoff','last','n']],other[['age','cutoff','last','n']])
    return tab,f

def stats(split,rule,tab,f,y):
    a=tab.active
    return dict(split=split,rule=rule,assigned=len(tab),prior_repair=int((~a&y.event.eq(1)).sum()),
             followup_ended=int((~a&y.event.eq(0)).sum()),short=int((a&(tab.n<4)).sum()),
             eligible=len(f),all_repairs=int(f.event.sum()),within=int(f.hit.sum()),
             late=int((f.event.eq(1)&(f.U>H)).sum()),at_H=int((f.hit&(f.U==H)).sum()),
             censored_before_H=int((f.event.eq(0)&(f.U<H)).sum()),no_next_read=int((f.no_next).sum()),
             lag_median=f.lag.median(),same_age=int(f.lag.eq(0).sum()),
             repair_or_later_inputs=int(((f['last']>=f.Y)&f.event.eq(1)).sum()))

def lead_table(split,rule,f):
    for group,g in [('all',f[f.event.eq(1)]),('within120',f[f.hit])]:
        for name in ['U','from_reading']:
            t=g[name]
            yield dict(split=split,rule=rule,repairs=group,clock=name,n=len(t),minimum=t.min(),
                    q25=t.quantile(.25),median=t.median(),q75=t.quantile(.75),maximum=t.max(),
                    le_1=int((t<=1).sum()),le_6=int((t<=6).sum()),le_12=int((t<=12).sum()))

def trigger(rows,plan,y,baseline):
    # First arrival in the specified interval is identifiable on arrival.
    t=rows[T]
    a=rows[K].map(plan)
    first=rows.loc[(t>=a)&(t<=(a+12).round(6))].groupby(K)[T].min().reindex(plan.index)
    risk=y.Y>plan
    got=risk & (first<y.Y)
    x=available(rows,first.fillna(plan),got)
    seen=x.eligible
    lost=risk&~got
    end=lost&(y.Y<=(plan+12).round(6))
    assert int(seen.sum()+(got&~seen).sum()+lost.sum())==int(risk.sum())
    return dict(at_risk_at_plan=int(risk.sum()),arrival_eligible=int(seen.sum()),
                short_at_arrival=int((got&~seen).sum()),no_live_arrival=int(lost.sum()),
                repair_while_waiting=int((end&y.event.eq(1)).sum()),
                censored_while_waiting=int((end&y.event.eq(0)).sum()),
                timeout=int((lost&~end).sum()),median_wait=(first-plan)[seen].median(),
                original_lost=int((baseline.eligible&~seen).sum()),newly_eligible=int((~baseline.eligible&seen).sum()))

def check():
    ids=pd.Index(range(7),name=K)
    plan=pd.Series(60.,index=ids)
    rows=pd.DataFrame({K:np.repeat(ids,7),T:np.tile([3.,4.,5.,48.,60.,60.2,190.],7)})
    y=pd.DataFrame(dict(Y=[60.,60.,60.2,180.,180.2,100.,181.],event=[1,0,1,1,1,0,0]),index=ids)
    tab,f=make(rows,plan,y)
    assert list(f.index)==[2,3,4,5,6] and f.hit.tolist()==[True,True,False,False,False]
    assert (f['last']==60).all() and f.loc[2,'U']==.2 and f.loc[4,'observed']==120
    t,g=make(rows,plan,y,12)
    assert (g['last']==48).all() and (g.U==f.U).all()
    assert (t.n==4).all() and tab.n.eq(5).all()
    plan.iloc[0]=139.6
    edge=pd.DataFrame({K:[0,0],T:[127.6,127.8]})
    assert available(edge,plan,y.Y>plan,12).loc[0,'last']==127.6
    print('Passed same-time repair/censor, reading at cutoff, U=120, late event and lag checks.')

def run():
    check()
    roster={p:pd.read_csv(B2/'data'/f'scheduled_{p}_schedule.csv',index_col=K) for p in ['train','val']}
    assert set(roster['train'].index).isdisjoint(roster['val'].index)
    ids=roster['train'].index.union(roster['val'].index)
    yall=pd.read_csv(sm.DATA/'train_tte.csv',index_col=K).loc[ids].rename(
        columns={'length_of_study_time_step':'Y','in_study_repair':'event'})
    blocks=[]; readouts=[]
    for raw in pd.read_csv(sm.DATA/'train_operational_readouts.csv',usecols=b.RAW,chunksize=60000):
        blocks.append(raw.loc[raw[K].isin(ids),[K,T]])
        readouts.append(raw.loc[raw[K].isin(roster['val'].index)&(raw[T]<=210)].copy())
    times=pd.concat(blocks,ignore_index=True)
    raw=pd.concat(readouts,ignore_index=True)
    spec=pd.read_csv(sm.DATA/'train_specifications.csv',usecols=[K,*b.SPEC_COLS])
    prep=joblib.load(B2/'data/random_preprocessor.joblib')
    anchor=np.load(B2/'data/development.npz')
    cohorts=[]; leads=[]; examples=[]
    for p,ref in roster.items():
        y=yall.loc[ref.index]
        rows=times[times[K].isin(ref.index)]
        last_seen=rows.loc[rows[T]<rows[K].map(y.Y)].groupby(K)[T].max()
        for name,j,delay in [('plan',0,0),('delay12',0,12)]+([('shift'+str(i),i,0) for i in range(1,4)] if p=='val' else []):
            a=schedule(ref.index,j)
            if j==0: np.testing.assert_array_equal(a,ref.age)
            tab,f=make(rows,a,y,delay)
            keep=np.rint(rows[T].to_numpy()*5).astype('int64')<=np.rint(rows[K].map(a).to_numpy()*5).astype('int64')-5*delay
            np.testing.assert_array_equal(keep,(rows[T]<=rows[K].map(tab.cutoff)).to_numpy())
            f['no_next']=last_seen.reindex(f.index)<=f.age
            if name=='plan':
                baseline=tab
                np.testing.assert_array_equal(tab.eligible,ref.status.eq('included'))
                for k,actual in [('id',f.index),('age',f.age),('u',f.U),('event',f.event),('hit',f.hit)]:
                    np.testing.assert_array_equal(anchor[p+'_'+k],actual)
                np.testing.assert_allclose(anchor[p+'_timing'][:,1:3],f[['n','lag']])
            if name=='delay12':
                assert set(f.index)<=set(baseline.index[baseline.eligible])
                assert (f.from_reading>12).all()
                if p=='train':
                    res=trigger(rows,a,y,baseline)
                    print('Readout trigger, training roster',res)
                    pd.DataFrame([res]).to_csv(ROOT/'arrival.csv',index=False)
            cohorts.append(stats(p,name,tab,f,y))
            leads.extend(lead_table(p,name,f))
            print(p,name,len(f),int(f.hit.sum()),'min from reading',f.loc[f.hit,'from_reading'].min())
            if p=='train': continue
            if 237 in f.index:
                examples.append(dict(rule=name,**f.loc[237].to_dict()))
            f.to_csv(ROOT/(name+'_ledger.csv'))
            if name=='plan': continue
            # No features computed until all rows after the data cutoff have been removed.
            inp=b.make_inputs(raw,spec,f.cutoff,prep)
            np.testing.assert_allclose(inp['timing'][:,1],f.n)
            np.testing.assert_allclose(inp['timing'][:,2]+delay,f.lag,atol=1e-5)
            inp['timing'][:,2]=f.lag
            inp.update(age=f.age.to_numpy(),u=f.U.to_numpy(),event=f.event.to_numpy(bool))
            if name=='delay12':
                altered=raw.loc[raw[T]<=raw[K].map(f.cutoff)].sample(frac=1,random_state=42)
                test=b.make_inputs(altered,spec,f.cutoff,prep)
                np.testing.assert_array_equal(test['x'],inp['x'])
                print('Deleting all readings after A-12 and shuffling reproduced all tensors.')
            np.savez_compressed(ROOT/(name+'.npz'),**{'val_'+k:v for k,v in inp.items()})
    pd.DataFrame(cohorts).to_csv(ROOT/'cohorts.csv',index=False)
    pd.DataFrame(leads).round(5).to_csv(ROOT/'leads.csv',index=False)
    pd.DataFrame(examples).to_csv(ROOT/'example237.csv',index=False)
    print('Eligibility and input boundaries unchanged under altered future time and flipped future status.')

if __name__=='__main__': run()
