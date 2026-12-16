"""Synthetic and train-prefix checks for B7. No GPU needed."""
import unittest
from types import SimpleNamespace
import torch
import numpy as np
import pandas as pd
from data7 import SENSORS,KEY,TIME,features,make
from fit7 import scale_stats,numeric,attach,offset_for,D
from scania import canonicalize
from teacher import statistics,unpack


class B7Checks(unittest.TestCase):
    def test_time_causal(self):
        raw = pd.DataFrame(2.,index=np.arange(12),columns=SENSORS)
        raw[KEY] = [1]*6+[2]*6
        raw[TIME] = np.tile(np.arange(6),2)
        ages = pd.Series([3.,4.],index=[1,2])
        _,_,names,n = features(raw,ages)
        scaler = dict(names=names,continuous=n,mean=np.zeros(n),scale=np.ones(n))
        a,x = make(raw,ages,scaler)
        raw.loc[raw[TIME]>raw[KEY].map(ages),SENSORS] = 1.e9
        b,y = make(raw.sample(frac=1,random_state=3),ages,scaler)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(x[:,0],[3]*4+[4]*5)

    def test_numeric_input_equal_with_different_padding(self):
        rng = np.random.default_rng(43)
        m = np.arange(32)<np.array([4,7,15,32])[:,None]
        x = rng.uniform(0,1,(4,32,D)).astype('f')
        x[~m] = 0.
        mean,sd = [torch.tensor(t) for t in scale_stats(x,m)]
        x[~m] = 991
        for a,b in zip((mean,sd),scale_stats(x,m)):
            np.testing.assert_array_equal(a,b)
        z = torch.tensor(x)
        valid = torch.tensor(m)
        raw,pm = canonicalize(z,valid)
        before = raw.clone()
        net = SimpleNamespace(rformer=torch.nn.Identity())
        handle = attach(net,mean,sd)
        try:
            out = net.rformer(raw)
        finally:
            handle.remove()
        dense = numeric(z,valid,mean,sd)
        expected,pm2 = canonicalize(dense.masked_fill(~valid[:,:,None],0),valid)
        # canonicalize uses channel 0 to infer valid patches, hence must precede scaling.
        torch.testing.assert_close(out,expected)
        torch.testing.assert_close(raw,before)
        self.assertTrue((dense[~valid]==0).all())
        self.assertEqual(pm.sum(1).tolist(),[1,2,4,8])

    def test_unchanged_teacher(self):
        rng = np.random.default_rng(23)
        x = torch.tensor(rng.uniform(0,1,(3,32,202)),dtype=torch.float32)
        m = torch.arange(32)<torch.tensor([7,22,32])[:,None]
        extra = torch.randn(3,32,72)
        z = torch.cat([x[:,:,:-16],extra,x[:,:,-16:]],2)
        original = statistics(*unpack(canonicalize(x,m)[0]))
        extended = statistics(*unpack(canonicalize(z,m)[0]))
        torch.testing.assert_close(original,extended,atol=0,rtol=0)

    def test_offset(self):
        ends = torch.tensor([12.,24.,36.,48.,60.,72.,84.,96.,108.,120.])
        d = dict(t=torch.tensor([12.,12.,11.,120.,121.]),e=torch.tensor([True,False,False,True,True]))
        bias = offset_for(d,ends)
        self.assertAlmostEqual(bias[0].exp().item(),1.5/3.5)
        self.assertAlmostEqual(bias[-1].exp().item(),1.)
        self.assertAlmostEqual(bias[1].exp().item(),.5/2.5)


if __name__=='__main__':
    unittest.main()
