"""CPU checks. No model fitting, model checkpoint or vehicle data needed."""
import unittest
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scania_revision.horizon_loss import horizon_loss
from src.models.utils.lossfunction import discrete_survival_nll_pure
from boundary import administrative_label, absolute_target


class BoundaryTests(unittest.TestCase):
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
