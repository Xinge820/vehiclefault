"""B2 paired evaluation; no re-selection of checkpoints after adjusting offsets."""
from fit import HERE,OLD,DATA,SEEDS,b,torch,np,json,hashlib,previous
from offset import src,aligned,ARMS,time
from refine import refined
from analyze_roles import a,pd,CensoringDistributionEstimator,spearmanr
import argparse

def evaluate(seeds,arms,save):
    data=np.load(DATA)
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    u,e=data['val_u'],data['val_event']
    hit=e&(u<=120)
    n=len(e)
    train=a.Surv.from_arrays(data['train_event'],data['train_u'])
    valid=a.Surv.from_arrays(hit,np.minimum(u,121.))
    cens=CensoringDistributionEstimator().fit(train)
    wc=(e[:,None]&(u[:,None]<=a.END))/cens.predict_proba(np.minimum(u,120))[:,None]
    ws=(u[:,None]>a.END)/cens.predict_proba(a.END)
    w=a.weights(n)
    idx,pairs=a.matrices(u,e)
    assert n==2941 and pairs.sum()==330702 and hit.sum()==146
    scores=[];dist={};risk={};diffs=[];details=[]
    for name in arms:
        arm=name.removesuffix('_O').removesuffix('_R')
        adj=name!=arm
        aibs=[];errs=[];ranks=[];tranks=[]
        for seed in seeds:
            base=src('Base',seed)
            orig=src(arm,seed)
            path=refined(arm,seed) if name.endswith('_R') else aligned(arm,seed) if adj else orig
            meta=json.loads((orig/'verified.json').read_text())
            marker=json.loads((path/'verified.json').read_text())
            ref=json.loads((base/'verified.json').read_text())
            assert marker['epoch']==meta['epoch']==np.argmax(meta['history'])+1
            assert marker['seed']==meta['seed']==seed
            assert marker['data_sha256']==meta['data_sha256']==sha and marker['replay_max']<=1e-6
            shared=min(len(meta['orders']),len(ref['orders']))
            assert shared>=6 and meta['orders'][:shared]==ref['orders'][:shared]
            if arm in ('Center','Init'):
                scale=json.loads((orig.parents[2]/f'init{seed}.json').read_text())
                assert scale['initial']==ref['initial'] and scale['adjusted']==meta['initial']
                np.testing.assert_allclose(scale['G_init'],scale['L_rescaled'],rtol=5e-5)
                if arm=='Center':assert scale['max_mean_shift']<2e-6
            else:
                assert meta['initial']==ref['initial']
            with np.load(path/'val.npz') as p,np.load(base/'val.npz') as q:
                np.testing.assert_array_equal(p['teacher'],q['teacher'])
                np.testing.assert_array_equal(p['id'],data['val_id'])
                np.testing.assert_array_equal(p['age'],data['val_age'])
                np.testing.assert_array_equal(p['edges'],a.END)
                _,mu,S=a.areas(p['S'],p['edges'])
                np.testing.assert_allclose(mu,time(S))
                routes=np.bincount(p['router'].ravel().astype(int),minlength=3)
            r=1-S[:,-1]
            risk[name,seed]=r
            ibs=a.trapezoid(wc*S**2+ws*(1-S)**2,a.END,axis=1)/108
            np.testing.assert_allclose(ibs.mean(),a.integrated_brier_score(train,valid,S,a.END))
            c=a.simple(r,u,e)
            if not adj:np.testing.assert_allclose(c,meta['best'])
            err=mu[hit]-u[hit]
            aibs.append(ibs);errs.append(err**2);ranks.append(r);tranks.append(-mu)
            scores.append(dict(arm=name,seed=seed,epoch=marker['epoch'],C120=c,C_mean120=a.simple(-mu,u,e),
                IBS=ibs.mean(),RMSE=np.sqrt(np.mean(err**2)),risk=r.mean(),risk_repairs=r[hit].mean(),
                risk_known_later=r[u>120].mean(),pred_time_repairs=mu[hit].mean(),obs_time_repairs=u[hit].mean(),
                time_bias=err.mean(),fraction_late=(err>0).mean(),route0=routes[0],route1=routes[1],route2=routes[2]))
        wh=w[:,hit]
        dist[name]={'C120':a.boot(ranks,u,e,120.,w)[1],'C_mean120':a.boot(tranks,u,e,120.,w)[1],
            'IBS':w@np.mean(aibs,axis=0)/n,'RMSE':np.sqrt(wh@np.stack(errs).T/wh.sum(1,keepdims=True)).mean(1)}
    scores=pd.DataFrame(scores)
    means=scores.groupby('arm',sort=False).mean().drop(columns=['seed','epoch','route0','route1','route2'])
    for name in arms:
        for ctrl in arms:
            if name==ctrl:continue
            for k in dist[name]:
                low,high=np.quantile(dist[name][k]-dist[ctrl][k],[.025,.975])
                diff=scores.loc[scores.arm==name,k].to_numpy()-scores.loc[scores.arm==ctrl,k].to_numpy()
                better=diff>0 if k.startswith('C') else diff<0
                diffs.append(dict(arm=name,control=ctrl,metric=k,delta=diff.mean(),lo=low,hi=high,
                    wins=better.sum(),**{f'delta_{s}':v for s,v in zip(seeds,diff)}))
        for seed in seeds:
            def credit(label):return a.credit(risk[label,seed],idx,pairs)[pairs]
            c,g,l,base=[credit(k) for k in (name,'G','L','Base')]
            dg=c-g
            row=dict(arm=name,seed=seed,pairs=len(c),rho_G=spearmanr(risk[name,seed],risk['G',seed]).statistic,
                       rho_L=spearmanr(risk[name,seed],risk['L',seed]).statistic,
                       net_G=dg.sum(),net_Base=(c-base).sum(),gains_G=dg.clip(min=0).sum(),losses_G=-dg.clip(max=0).sum())
            for label,m in [('L_only',(l==1)&(g==0)),('G_only',(l==0)&(g==1)),('both_right',(g==1)&(l==1)),('both_wrong',(g==0)&(l==0))]:
                row[label]=c[m].mean()
                row[label+'_n']=int(m.sum())
            details.append(row)
    diffs=pd.DataFrame(diffs)
    details=pd.DataFrame(details)
    rates=details.groupby('arm',sort=False).mean().drop(columns='seed')
    print(means[['C120','C_mean120','IBS','RMSE','risk','pred_time_repairs']].round(6).to_string())
    print(rates[['L_only','G_only','rho_G','net_G','net_Base']].round(5).to_string())
    if save:
        dest=HERE/'reports'
        dest.mkdir(exist_ok=True)
        for label,tbl in [('scores',scores),('means',means.reset_index()),('paired',diffs),('cases',details),('rates',rates.reset_index())]:
            tbl.to_csv(dest/(label+'.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--refine',action='store_true')
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    arms=list(ARMS)+([] if args.raw else [k+'_O' for k in ARMS if k!='Base'])
    if args.refine:arms.extend(k+'_R' for k in ARMS)
    evaluate(args.seeds,arms,args.save)
