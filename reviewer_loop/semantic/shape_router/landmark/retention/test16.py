"""Synthetic, CPU-only tests for B16. No private inputs."""
import unittest
from final16 import anchor
from retain16 import directions,preserve,update,torch,np
from probe16 import crossfit
from decompose16 import separate
from rank16 import pair_step
from rankscore16 import pairs_by_length


class Retention(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(167)
        self.D=self.rng.normal(size=(3,64,10))
        self.W=self.rng.normal(size=(64,10))
        self.x=self.rng.normal(size=(500,64))
        self.tr=dict(orig=self.D,w=self.W,x=self.x)

    def test_null_space(self):
        q=directions(self.x,self.W,self.D,3)
        np.testing.assert_allclose(q.T@q,np.eye(3),atol=1e-12)
        for d in self.D:
            np.testing.assert_allclose(q.T@(d+self.W),0,atol=1e-12)

    def test_anchor(self):
        ref=self.D.mean(0)
        out=anchor(self.D,ref,[0,1])
        np.testing.assert_allclose(out[:2].mean(2),self.D[:2].mean(2),atol=1e-12)
        for j in (0,1):
            np.testing.assert_allclose(np.diff(out[j]),np.diff(ref),atol=1e-12)
        np.testing.assert_array_equal(out[2],self.D[2])

    def test_retained_signal(self):
        h=self.rng.normal(size=(len(self.x),90))
        y=h[:,1:2]
        dw,db=preserve(self.tr,h,y)
        adjust=h@dw+db
        np.testing.assert_allclose(adjust.mean(0),0,atol=1e-12)
        self.assertGreater(np.linalg.norm(adjust),1)
        for d in self.D:
            np.testing.assert_allclose((self.x+adjust)@(self.W+d),self.x@(self.W+d),atol=1e-11)

    def test_shared_update(self):
        st={'3.weight':torch.ones(5,3),'3.bias':torch.zeros(5)}
        new=update(st,np.ones((3,5)),np.ones(5))
        self.assertEqual(new['3.weight'].sum(),30)
        self.assertEqual(st['3.weight'].sum(),15)
        self.assertEqual(new['3.bias'].sum(),5)

    def test_vehicle_exclusion(self):
        fold=np.repeat(np.arange(5),100)
        y=self.rng.normal(size=(500,2))
        pred=crossfit(self.x,y,fold)
        y[fold==1]+=10
        np.testing.assert_array_equal(crossfit(self.x,y,fold)[fold==1],pred[fold==1])

    def test_nll_components(self):
        old=self.rng.normal(size=(6,10))
        u=np.array([.5,12,35,90,119,120])
        event=np.array([False,True]*3)
        a,b,d=separate(old,old+.1,u,event)
        np.testing.assert_allclose(a,d,atol=1e-12)
        diff=self.rng.normal(size=(6,10))
        new=old+(diff-diff.mean(1,keepdims=True))
        a,b,d=separate(old,new,u,event)
        np.testing.assert_allclose(b,d,atol=1e-12)
        self.assertAlmostEqual(d[0],0)

    def test_rank_constraints(self):
        x=self.x
        z=x[:,0]
        a,b=self.rng.integers(len(z),size=(2,1800))
        step=pair_step(x,z,a,b,1.,8)
        self.assertGreater(np.linalg.norm(step),0)
        self.assertAlmostEqual((x@step).mean(),0)
        self.assertAlmostEqual((x@step)@z,0)

    def test_comparable_pairs(self):
        d=dict(n=np.array([4,13,25,30]),u=np.array([10,20,40,50]),event=np.array([True,False,False,True]))
        r=np.array([1,1,1,2])
        z=np.array([3.,2.,1.,4.])
        rows=list(pairs_by_length(d,r,z,-z))
        self.assertEqual(sum(row['pairs'] for row in rows),2)
        self.assertEqual(sum(row['contribution'] for row in rows),1.)


if __name__=='__main__':unittest.main()
