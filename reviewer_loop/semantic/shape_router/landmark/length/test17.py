"""All tests use synthetic inputs."""
import unittest
from guard17 import space
from score17 import np,band,masks,step,pairs,s


class Comparability(unittest.TestCase):
    def test_bands(self):
        np.testing.assert_array_equal(band([4,12,13,24,25,32]),[0,0,1,1,2,2])

    def test_directions(self):
        n=np.array([13,25,26,24,30,10])
        age=np.array([1,13,14,9,15,1])
        u=np.array([10,12,20,21,10,13])
        ix,g=masks(n,age,u,np.array([1,1,0,0,0,1],bool))
        self.assertEqual(g[1].sum(),2)
        self.assertEqual(g[2].sum(),1)
        np.testing.assert_array_equal(g[0],g[1]|g[2])
        np.testing.assert_array_equal(g[0],g[3]|g[4])
        self.assertFalse((g[1]&g[2]).any())
        self.assertFalse(g[1][0,4])
        self.assertTrue(g[3][0,1])
        self.assertTrue(g[4][0,2])

    def test_pair_sampling(self):
        d=dict(schedule=np.repeat(np.arange(4),6),n=np.tile([5,15,28,22,16,30],4),
               id=np.tile(np.arange(6),4),u=np.tile([1,2,3,3,9,12],4),event=np.ones(24,bool))
        for within in [True,False]:
            l,r=pairs(d,within,42)
            self.assertTrue(len(l)>0)
            self.assertTrue((d['u'][l]<d['u'][r]).all())
            self.assertTrue(((band(d['n'][l])==band(d['n'][r]))==within).all())
            self.assertTrue((d['n'][l]>=13).all())

    def test_constraints(self):
        rng=np.random.default_rng(743)
        x=rng.normal(size=(300,22))
        z=rng.normal(size=len(x))
        l,r=rng.integers(len(z),size=(2,800))
        a=x@step(x,z,l,r,1.)
        self.assertAlmostEqual(a.mean(),0)
        self.assertAlmostEqual(a@z,0)
        age=rng.uniform(0,130,len(z))
        n=rng.integers(4,33,len(z))
        P=space(dict(x=x,age=age,n=n),z)
        for j in range(3):
            m=band(n)==j
            for w in [age,z,np.ones(len(z))]:
                np.testing.assert_allclose(w[m]@x[m]@P,0,atol=1e-8)


if __name__=='__main__':unittest.main()
