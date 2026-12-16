"""Small synthetic invariance, censoring and accounting tests."""
import unittest
from explain18 import mix,attribute,masks,np
from strata18 import partitions,risk_derivative
from fit18 import fit,update,s
from reverse18 import reverse_gradient


class Checks(unittest.TestCase):
    def test_comparators(self):
        n=np.array([12,13,18,19,24,25,32,25])
        u=np.array([1,2,3,4,5,2,6,1])
        e=np.array([1,1,1,1,1,1,0,0],bool)
        ix,g=masks(n,n,u,e)
        self.assertEqual(g[1].sum(),4)
        self.assertEqual(g[2].sum(),3)
        np.testing.assert_array_equal(g[1],g[7]|g[8])
        self.assertFalse((g[7]&g[8]).any())
        self.assertEqual(g[9].sum(),1)
        out=attribute(g[:3],ix,n,u.astype(float),-u.astype(float))
        np.testing.assert_allclose(out['total'],1)
        np.testing.assert_array_equal(mix(u,u),u)

    def test_known_bins(self):
        hit,known=fit.targets(np.array([6,12,13,120,121]),np.array([0,0,1,1,1],bool))
        np.testing.assert_array_equal(hit.sum(1),[0,0,1,1,0])
        np.testing.assert_array_equal(known.sum(1),[0,1,2,10,10])

    def test_derivative(self):
        rng=np.random.default_rng(98)
        z=rng.normal(-4,1,(800,10))
        x=rng.normal(size=(800,40))
        n=rng.integers(4,33,len(x))
        u=rng.uniform(1,180,len(x))
        event=rng.random(len(x))<.3
        d=dict(id=np.arange(len(x)),schedule=np.arange(len(x))%4,n=n,u=u,event=event)
        grad,J,count=reverse_gradient(d,x,z)
        r,_=risk_derivative(z)
        np.testing.assert_allclose(J,(risk_derivative(z+1e-5)[0]-risk_derivative(z-1e-5)[0])/2e-5,atol=1e-8)
        self.assertGreater(count,0)
        groups=partitions(n,r)
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)),d['id'])
        self.assertEqual(len(groups),16)
        def objective(t):
            risk=risk_derivative(z+t*x[:,0,None])[0]
            val=0
            for k in range(4):
                m=d['schedule']==k
                ix,g=masks(n[m],n[m],u[m],event[m])
                i,j=np.where(g[2])
                val+=(1/(1+np.exp(risk[m][j]-risk[m][ix[i]]))).sum()
            return val/count
        self.assertAlmostEqual((objective(1e-6)-objective(-1e-6))/2e-6,grad[0],places=7)
        for v in update(x,n,z,u,event).values():
            for group in range(4):
                m=np.digitize(n,[13,19,25])==group
                self.assertAlmostEqual((x[m]@v).mean(),0)


if __name__=='__main__':unittest.main()
