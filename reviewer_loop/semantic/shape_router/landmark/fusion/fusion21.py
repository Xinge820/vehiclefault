"""Scale only the between-vehicle semantic component. Reuse B20 training verbatim."""
from probe21 import *


def hook(mean,gain):
    def apply(module,args):
        return (boost(args[0],mean,gain),)
    return apply


def run(model,rows,ctx,weight,sha):
    stats=[]
    for i in SEEDS:
        start(model,i)
        mu,center,gain,info=reference(model,rows,ctx,i)
        stats.append(info)
        stats.extend(diagnose(model,rows,ctx,i,mu,center,gain))
        pd.DataFrame(stats).to_csv(OUT/'scale.csv',index=False)
        folder=ROOT/f'runs/Gain/run{i}'
        folder.mkdir(exist_ok=True,parents=True)
        coeff=folder/'scaling.npz'
        if not coeff.exists():np.savez(coeff,mean=center.cpu().numpy(),gain=gain)
        with np.load(coeff) as ref:
            np.testing.assert_array_equal(center.cpu().numpy(),ref['mean'])
            assert gain==ref['gain']
        h=model.net.fusion_proj.register_forward_pre_hook(hook(center,gain))
        try:
            with patch.object(tr,'ROOT',ROOT):
                tr.train(model,rows,ctx,weight,sha,i,'Gain')
        finally:h.remove()


if __name__=='__main__':run(*prepare())
