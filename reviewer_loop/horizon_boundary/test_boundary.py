"""CPU checks. No model fitting, model checkpoint or vehicle data needed."""
import unittest
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from scania_revision.horizon_loss import horizon_loss
from src.utils.lossfunction import discrete_survival_nll_pure
from src.data.scania_survival import administrative_label, absolute_target, saved_horizon
from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor
from src import train_scania_survival as legacy
import run_scania_sur as current
import eval4downstream as evaluation
sys.path.insert(0, str(ROOT/'src/baselines/scania'))
from exp import run_scania_update as baseline


class BoundaryTests(unittest.TestCase):
    def test_absolute_entries(self):
        prep=ScaniaTransformerPreprocessor(patch_len=2,stride=2,max_patches=2)
        edges=np.array([0.,385.616,510.001])
        times=np.array([1.,400.,405.,511.])
        h=saved_horizon({'T_max':510.,'global_T_max':510.},edges)
        self.assertEqual(h,510.)
        self.assertEqual(saved_horizon({'global_T_max':510.},edges),510.)
        self.assertEqual(saved_horizon({},edges),510.001)
        with self.assertRaises(ValueError):
            saved_horizon({'T_max':510.,'global_T_max':511.},edges)
        for y,d in [(450.,1),(510.,1),(510.0001,1),(550.,1),(600.,0),(442.,0)]:
            ts=times[times<y]
            v=dict(vid=4,seq=ts[:,None],time_raw=ts,tte=y,repair_flag=d)
            a=current.ScaniaSurvivalDataset([v],prep,edges,T_max=h)
            b=legacy.ScaniaSurvivalDataset([v],prep,edges,T_max=h)
            c=evaluation.ScaniaInternalSurvDataset([v],h,prep,0.,edges)
            z=baseline.ScaniaSurvivalDataset([v],edges,prep,T_max=h)
            expected=int(d and y<=h)
            for ds in [a,b]:
                self.assertEqual(ds.event_flags,[expected])
            for ds,idx in [(a,5),(b,5),(c,4),(z,5)]:
                self.assertEqual((ds[0][2].item(),ds[0][3].item(),ds[0][idx].item()),(1,expected,min(y,h)))
            self.assertEqual(c[0][-1].item(),405.)
            self.assertEqual(z[0][-1].item(),405.)
            self.assertTrue(torch.equal(a[0][0],c[0][0]))
            self.assertLessEqual(a[0][0].max().item(),h)
            self.assertEqual((v['tte'],v['repair_flag']),(y,d))

    def test_residual_clock(self):
        prep=ScaniaTransformerPreprocessor(patch_len=2,stride=2,max_patches=2)
        edges=np.array([0.,60.,120.001])
        # Only permitted landmark is age 300. An absolute cutoff at 120 would be wrong.
        ts=np.array([250.,300.,400.])
        for t,d,expected in [(420.,1,(120.,1)),(423.,1,(120.,0)),(500.,0,(100.,0))]:
            v=dict(vid=5,seq=ts[:,None],time_raw=ts,tte=t,repair_flag=d)
            a=current.ScaniaSurvivalDataset([v],prep,edges,T_max=120.,landmark_mode='random_fixed')
            c=evaluation.ScaniaInternalSurvDataset([v],120.,prep,0.,edges,
                                                  landmark_mode='random_fixed',label_time='residual')
            self.assertEqual((a[0][5].item(),a[0][3].item()),expected)
            self.assertEqual((c[0][4].item(),c[0][3].item()),expected)
            self.assertTrue(torch.equal(a[0][0],c[0][0]))
            self.assertEqual(c[0][-1].item(),300.)

    def test_at_and_beyond(self):
        for t in (450.,500.,510.,np.nextafter(510.,np.inf),550.,600.):
            for d in (0,1):
                record={'tte':t,'repair_flag':d}
                target=absolute_target(record,[0.,385.616,510.001],510.)
                self.assertEqual(target,(min(t,510.),int(t<=510 and d==1),1))
                self.assertEqual(record['tte'],t)
                self.assertEqual(record['repair_flag'],d)

    def test_legacy_last_bin(self):
        # h=(0.2,0.7) gives p(last)=0.56 and survival past H=0.24.
        z=torch.logit(torch.tensor([[.2,.7]],dtype=torch.float64))
        for t,d,likelihood in [(510.,1,.56),(510.,0,.24),(550.,1,.24),(600.,0,.24)]:
            _,event,j=absolute_target(dict(tte=t,repair_flag=d),[0.,385.616,510.001],510.)
            loss=discrete_survival_nll_pure(z,torch.tensor([j]),torch.tensor([event]))
            self.assertAlmostEqual(float(loss),-np.log(likelihood),places=7)

    def test_current_horizon(self):
        t=torch.tensor([11.,12.,120.,120.,121.,150.,150.],dtype=torch.float64)
        e=torch.tensor([False,True,False,True,True,True,False])
        z=torch.linspace(-3.,1.,70,dtype=t.dtype).view(-1,10).requires_grad_()
        edges=torch.arange(12.,121.,12.,dtype=t.dtype)
        raw=horizon_loss(z,t,e,edges)
        transformed=[administrative_label(float(x),int(d),120.) for x,d in zip(t,e)]
        y,d=zip(*transformed)
        bounded=horizon_loss(z,torch.tensor(y,dtype=t.dtype),torch.tensor(d,dtype=torch.bool),edges)
        for a,b in zip(raw,bounded):torch.testing.assert_close(a,b,atol=0,rtol=0)
        g1,g2=[torch.autograd.grad(p.objective(),z)[0] for p in (raw,bounded)]
        torch.testing.assert_close(g1,g2,atol=0,rtol=0)
        self.assertLess(g1[3,-1],0.)
        self.assertGreater(g1[4,-1],0.)

    def test_invalid(self):
        for args in [(0,1,510),(20,2,510),(25,0,-1),(float('nan'),1,510)]:
            with self.assertRaises(ValueError):administrative_label(*args)


if __name__=='__main__':unittest.main()
