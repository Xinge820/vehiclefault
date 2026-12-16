"""CPU checks for snapshot isolation and cutoff-safe diagnostics."""
import unittest
import numpy as np
import pandas as pd
import torch
from fit9 import Window
from probe9 import KEY, TIME, COLS, last
from calibrate9 import adjust, balance
from window9 import project


class TestSnapshots(unittest.TestCase):
    def test_window_and_rollback(self):
        model = torch.nn.Linear(2,1)
        model.bias.requires_grad_(False)
        win = Window(model)
        for i in range(1,9):
            with torch.no_grad():
                model.bias.fill_(i)
                model.weight.fill_(i)
            with win.mean():
                self.assertEqual(model.weight[0,0].item(),np.mean(list(range(1,i+1))[-4:]))
                self.assertEqual(model.bias.item(),i)
            self.assertEqual(model.weight[0,0].item(),i)
        with self.assertRaisesRegex(RuntimeError,'abort'):
            with win.mean():
                self.assertEqual(model.weight[0,0].item(),7.25)
                raise RuntimeError('abort')
        self.assertEqual(model.weight[0,0].item(),8.)

    def test_identical_optimizer_path(self):
        torch.manual_seed(42)
        nets = [torch.nn.Linear(2,1) for _ in range(2)]
        nets[1].load_state_dict(nets[0].state_dict())
        opts = [torch.optim.AdamW(m.parameters()) for m in nets]
        win = Window(nets[0])
        for _ in range(10):
            x = torch.randn(5,2)
            for net,opt in zip(nets,opts):
                opt.zero_grad()
                net(x).square().mean().backward()
                opt.step()
            with win.mean(), torch.no_grad():
                nets[0](x)
            for p,q in zip(*[m.parameters() for m in nets]):
                torch.testing.assert_close(p,q,atol=0,rtol=0)

    def test_future_excluded_and_order_preserved(self):
        ages = pd.Series([4.,5.],index=[22,11])
        x = pd.DataFrame(0.,columns=COLS,index=range(12))
        x[KEY] = np.repeat([11,22],6)
        x[TIME] = np.tile(np.arange(1.,7.),2)
        x[COLS[0]] = x[KEY]+x[TIME]
        baseline = last(x,ages)
        np.testing.assert_allclose(baseline[1][:,0],np.log1p([26.,16.]))
        x.loc[x[TIME]>x[KEY].map(ages),COLS] = 1e10
        for a,b in zip(baseline,last(x.sample(frac=1,random_state=7),ages)):
            np.testing.assert_array_equal(a,b)

    def test_valid_rows_only(self):
        x = pd.DataFrame(1.,columns=COLS,index=range(36))
        x[KEY] = 11
        x[TIME] = np.arange(1.,37.)
        x[COLS[0]] = x[TIME]
        d = dict(id=np.array([11]),age=np.array([35.]),valid=np.ones((1,32),bool),
                 x=np.log1p(np.arange(4.,36.)[None,:,None]))
        out = project(x,pd.Series([35.],index=[11]),d)
        np.testing.assert_allclose(out[0,:,0],np.log1p(np.arange(4.,36.)))

    def test_calibration_risk_sets(self):
        # A repair at the right boundary counts in that bin. A censor at
        # the boundary contributes one more non-event than one just before.
        t = np.r_[np.arange(12.,121.,12.),11.9,12.,120.1]
        e = np.r_[np.ones(10,bool),False,False,True]
        S = np.tile(.9**np.arange(1,11),(len(t),1))
        delta,events,n = balance(S,t,e)
        np.testing.assert_array_equal(n,np.r_[12,np.arange(10,1,-1)])
        np.testing.assert_array_equal(events,np.ones(10))
        np.testing.assert_allclose(adjust(S,delta)[0],np.cumprod(1-1/n))
        np.testing.assert_allclose(adjust(S,np.zeros(10)),S)


if __name__=='__main__':
    unittest.main()
