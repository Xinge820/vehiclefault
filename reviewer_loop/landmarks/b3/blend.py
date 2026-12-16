"""Can global averaging recover the target? Diagnostic only, no learned weights."""
from measure import ARMS,ROOT,B2,a,np,pd,Surv,integrated_brier_score
def main():
    d=np.load(B2/'data/development.npz')
    u,e=d['val_u'],d['val_event']
    ix,pair=a.matrices(u,e)
    tr=Surv.from_arrays(d['train_event'],d['train_u'])
    va=Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    w=a.weights(len(u))
    sets={}
    for name,path in ARMS.items():
        curves=[]
        for seed in a.SEEDS:
            folder=path/'fits/H120'/f'run{seed}'
            assert (folder/'verified.json').is_file()
            p=np.load(folder/'val.npz')
            for k in ('id','age'):
                np.testing.assert_array_equal(p[k],d['val_'+k])
            curves.append(p['S'])
        sets[name]=curves
    sets['all']=[c for curves in sets.values() for c in curves]
    table=[]
    for name,curves in sets.items():
        mat=np.stack([a.credit(-a.areas(s,a.END)[1],ix,pair)[pair] for s in curves])
        avg=np.mean(curves,axis=0)
        _,m,s=a.areas(avg,a.END)
        np.testing.assert_allclose(m,np.mean([a.areas(c,a.END)[1] for c in curves],axis=0))
        c,b,n=a.boot([-m],u,e,120,w)
        if name=='B2': base=c; base_boot=b
        lo,hi=np.quantile(b,[.025,.975])
        dl,dh=np.quantile(b-base_boot,[.025,.975])
        upper=mat.max(0)
        if name=='all':
            # Group by the earlier repair only, retaining all comparable partners.
            miss=np.zeros_like(pair,dtype=bool)
            miss[pair]=(upper==0)
            strata=[]
            for band,mask in [('0-12',u[ix]<=12),('12-48',(u[ix]>12)&(u[ix]<=48)),('48-120',u[ix]>48)]:
                total=int(pair[mask].sum())
                cnt=int(miss[mask].sum())
                strata.append(dict(earlier_repair=band,cars=int(mask.sum()),pairs=total,
                                   common_misses=cnt,share=cnt/total))
            assert sum(r['pairs'] for r in strata)==n
            pd.DataFrame(strata).to_csv(ROOT/'common_misses.csv',index=False)
        table.append(dict(arm=name,models=len(curves),C_mean120=c,low=lo,high=hi,
                        delta_vs_B2_avg=c-base,delta_lo=dl,delta_hi=dh,
                        C120=a.simple(1-s[:,-1],u,e),IBS=integrated_brier_score(tr,va,s,a.END),
                        pairs=n,unanimous_wrong=int((upper==0).sum()),best_tie=int((upper==.5).sum()),
                        bound_global_mix=upper.mean()))
        assert c<=upper.mean()+1.e-10
    frame=pd.DataFrame(table)
    print(frame.to_string(index=False))
    frame.to_csv(ROOT/'blend.csv',index=False)
if __name__=='__main__':
    main()
