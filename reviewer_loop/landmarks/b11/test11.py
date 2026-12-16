import unittest
import numpy as np
import torch
from fit11 import numeric,NUMERIC,b
from probe11 import GROUPS
from mix11 import allocation
from audit11 import across,common
from balance11 import drop_middle,factors
from fixed11 import amplitude


class Tests(unittest.TestCase):
    def test_numeric_channels(self):
        cols=np.concatenate(list(GROUPS.values()))
        np.testing.assert_array_equal(np.sort(cols),np.arange(274))
        x=torch.linspace(-7,7,3*274).reshape(1,3,274)
        raw=x.clone()
        mask=torch.tensor([[True,True,False]])
        args=(mask,torch.zeros(274),torch.ones(274))
        base=NUMERIC(x,*args)
        gains=torch.ones(274)
        gains[GROUPS['intensity']]=2
        gains[GROUPS['rate']]=.5
        gains[GROUPS['counters']]=.5
        got=numeric(x,*args)
        torch.testing.assert_close(got,base*gains)
        torch.testing.assert_close(x,raw)
        self.assertTrue(torch.all(got[~mask]==0))
        z=numeric(x[:,None],mask[:,None],*args[1:])
        torch.testing.assert_close(z[:,0],got)

    def test_mixed(self):
        a=allocation(np.array([3,4,3,3,4]),np.array([0,1,1,2,2]),10)
        np.testing.assert_array_equal(a[0],[0,1,1,2,2])
        np.testing.assert_array_equal(np.sort(a[:,[0,2,3]],axis=1),np.tile([0,1,2],(11,1)))
        self.assertTrue(np.all(a[:,1]!=a[:,4]))

    def test_strict_pairs(self):
        ids=np.array([1,2,3,4,5,6])
        d={'id':ids,'u':np.array([1.,1.,120.,121.,122.,130.]),
           'event':np.array([True,False,True,True,False,False])}
        risk={'first':lambda *args:-d['u'],'tie':lambda *args:np.zeros(6)}
        left=across('a',d,ids,risk)
        self.assertEqual(len(left['pair']),7)
        self.assertEqual(left['gap'].mean(),.5)
        d['u'][0]=120.
        right=across('b',d,ids,risk)
        r=common('a','b',left,right,ids)
        self.assertEqual(r['common_pairs'],6)
        self.assertAlmostEqual(r['composition']+r['shared_change'],r['right_all']-r['left_all'])

    def test_middle(self):
        mask=torch.arange(32)[None,:]<torch.arange(4,33)[:,None]
        new=drop_middle(mask)
        self.assertTrue(new[:,0].all())
        self.assertTrue(new[torch.arange(29),torch.arange(3,32)].all())
        torch.testing.assert_close((mask&~new).sum(1),torch.tensor([0]+[1]*28))
        self.assertTrue((~new|mask).all())

    def test_balance(self):
        x=torch.tensor([[[-1.],[1.]]]*2)
        y=x.clone()
        y[0]*=2
        y[1]*=1.5
        *_,gain=factors(x,y)
        np.testing.assert_allclose(gain,[2/3,4/3])
        class Add(torch.nn.Module):
            def forward(self,x,y):
                return x+y
        class Encoder:
            fusion_layer=Add()
        enc=Encoder()
        with amplitude(enc,*gain):
            self.assertAlmostEqual(enc.fusion_layer(torch.tensor(3.),torch.tensor(1.)).item(),10/3)
        self.assertEqual(enc.fusion_layer(3,1),4)


if __name__=='__main__':
    unittest.main()
