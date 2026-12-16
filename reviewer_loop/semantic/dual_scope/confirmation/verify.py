"""Fresh checkpoint reload on B2 and the three prespecified B4 shifts, development vehicles only."""
from train_centered import (HERE, DATA, b, SEEDS, checkpoint, load, record,
                            directory, hashlib, json, torch, np, argparse)
import pandas as pd
import analyze as a

B4 = DATA.parents[2] / "b4"
SCHEDULES = ("plan","shift1","shift2","shift3")
ARMS = ("Base","Center_O")

def data_for(key):
    if key not in SCHEDULES:
        raise ValueError(key)
    file = DATA if key == "plan" else B4 / f"{key}.npz"
    with np.load(file) as f:
        d = {k:f[k] for k in f.files if k.startswith("val_")}
    ledger = pd.read_csv(B4 / f"{key}_ledger.csv",index_col="vehicle_id")
    assert ledger.index.is_unique
    for field,values in [("id",ledger.index),("age",ledger.age),("u",ledger.U),
                         ("event",ledger.event)]:
        np.testing.assert_array_equal(d["val_"+field],values)
    np.testing.assert_array_equal(d["val_valid"].sum(1),np.minimum(ledger.n,32))
    with np.load(DATA) as f:
        assert set(f["train_id"]).isdisjoint(d["val_id"])
    return d

def replay(root, seeds):
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    datasets={k:data_for(k) for k in SCHEDULES}
    cohorts={k:b.base.cohort(d,"val","V2") for k,d in datasets.items()}
    net=b.model(202,10)
    checks=[]
    for seed in seeds:
        for arm in ARMS:
            source=directory(root,arm,seed)
            meta=record(source)
            assert meta["data_sha256"]==sha and meta["seed"]==seed
            ck=checkpoint(source)
            assert ck["epoch"]==meta["epoch"] and ck["seed"]==seed and ck["width"]==202
            np.testing.assert_array_equal(ck["edges"],a.END)
            load(net,ck)
            if arm=="Center_O":
                parent=checkpoint(directory(root,"Center",seed))
                assert parent["epoch"]==ck["epoch"]
                assert ck["state"].keys()==parent["state"].keys()
                for key,v in ck["state"].items():
                    assert torch.equal(v,parent["state"][key])
                torch.testing.assert_close(ck["offset"],parent["offset"]+meta["shift"],atol=0,rtol=0)
                assert abs(meta["after"]-meta["reference"])<1e-5
            for key,va in cohorts.items():
                S,r,t=b.evaluate(net,va,ck["offset"].cuda())
                ids=datasets[key]["val_id"]
                path=source/"val.npz" if key=="plan" else source/(key+".npz")
                if not path.exists():
                    assert key!="plan"
                    np.savez(path,S=S,id=ids,router=r,teacher=t,edges=ck["edges"])
                with np.load(path) as prior:
                    np.testing.assert_array_equal(prior["id"],ids)
                    np.testing.assert_array_equal(prior["router"],r)
                    np.testing.assert_array_equal(prior["teacher"],t)
                    np.testing.assert_allclose(prior["S"],S,atol=1e-6,rtol=1e-6)
                    if key=="plan":
                        checks.append(dict(seed=seed,arm=arm,epoch=ck["epoch"],routes_changed=0,
                                           max_abs=float(abs(prior["S"]-S).max())))
                print("CHECKED",seed,arm,key,len(ids),flush=True)
    pd.DataFrame(checks).to_csv(root/"replay.csv",index=False)

def score(root, seeds, schedules, save):
    from sksurv.nonparametric import CensoringDistributionEstimator
    with np.load(DATA) as f:
        train=a.Surv.from_arrays(f["train_event"],f["train_u"])
    censor=CensoringDistributionEstimator().fit(train)
    scores=[]; intervals=[]
    for key in schedules:
        d=data_for(key)
        u,e=d["val_u"],d["val_event"]
        hit=e&(u<=120.)
        valid=a.Surv.from_arrays(hit,np.minimum(u,121.))
        wc=(e[:,None]&(u[:,None]<=a.END))/censor.predict_proba(np.minimum(u,120.))[:,None]
        ws=(u[:,None]>a.END)/censor.predict_proba(a.END)
        weights=a.weights(len(u))
        wh=weights[:,hit]
        dist={}
        for arm in ARMS:
            risk=[]; times=[]; ibs=[]; sq=[]
            for seed in seeds:
                folder=directory(root,arm,seed)
                assert record(folder)["seed"]==seed
                name="val.npz" if key=="plan" else key+".npz"
                with np.load(folder/name) as z:
                    np.testing.assert_array_equal(z["id"],d["val_id"])
                    np.testing.assert_array_equal(z["edges"],a.END)
                    if key=="plan":
                        np.testing.assert_array_equal(z["age"],d["val_age"])
                    _,mu,S=a.areas(z["S"],a.END)
                risk.append(1-S[:,-1])
                times.append(-mu)
                loss=a.trapezoid(wc*S**2+ws*(1-S)**2,a.END,axis=1)/108
                np.testing.assert_allclose(loss.mean(),a.integrated_brier_score(train,valid,S,a.END))
                ibs.append(loss)
                sq.append((mu[hit]-u[hit])**2)
                scores.append(dict(schedule=key,seed=seed,arm=arm,n=len(u),repairs=int(hit.sum()),
                    C120=a.simple(risk[-1],u,e),C_mean120=a.simple(-mu,u,e),
                    IBS=loss.mean(),event_RMSE=np.sqrt(sq[-1].mean())))
            dist[arm]=dict(C120=a.boot(risk,u,e,120.,weights)[1],
                C_mean120=a.boot(times,u,e,120.,weights)[1],
                IBS=weights@np.mean(ibs,axis=0)/len(u),
                event_RMSE=np.sqrt(wh@np.stack(sq).T/wh.sum(1,keepdims=True)).mean(1))
        block=pd.DataFrame(scores)
        block=block[block.schedule==key]
        for metric in dist["Base"]:
            ref,alt=[block.loc[block.arm==arm,metric].to_numpy() for arm in ARMS]
            delta=alt-ref
            low,high=np.quantile(dist["Center_O"][metric]-dist["Base"][metric],[.025,.975])
            wins=(delta>0) if metric.startswith("C") else (delta<0)
            intervals.append(dict(schedule=key,metric=metric,base=ref.mean(),candidate=alt.mean(),
                delta=delta.mean(),low=low,high=high,wins=int(wins.sum()),
                **{f"delta_{s}":v for s,v in zip(seeds,delta)}))
    result=pd.DataFrame(intervals)
    print(result.round(6).to_string(index=False))
    if save:
        pd.DataFrame(scores).to_csv(root/"scores.csv",index=False)
        result.to_csv(root/"paired.csv",index=False)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=type(HERE),default=HERE/"runs")
    cli.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    cli.add_argument("--replay",action="store_true")
    cli.add_argument("--plan-only",action="store_true")
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    if args.replay:replay(args.root,args.seeds)
    score(args.root,args.seeds,("plan",) if args.plan_only else SCHEDULES,args.save)
