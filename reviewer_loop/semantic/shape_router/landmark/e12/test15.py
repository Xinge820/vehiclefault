"""Synthetic tests only. No Scania files, weights or GPU needed."""
import unittest
from unittest.mock import patch
from views15 import summaries
from final15 import shuffle_groups
from within15 import within
from switch15 import paired
from roles15 import within_shuffle,roles
from cross15 import contrast
from fit15 import np,pd,ridge
from exchange14 import exchange


class Specialization(unittest.TestCase):
    def test_history_views(self):
        x=np.zeros((1,7,2))
        x[0,:6]=np.column_stack([np.log1p(np.arange(6)),np.arange(6)])
        m=np.arange(7)[None,:]<6
        v=summaries(x,m)
        x[0,-1]=[1,-999]
        for a,b in zip(v,summaries(x,m)):
            np.testing.assert_allclose(a,b,atol=1e-12)
        np.testing.assert_allclose(v[1][0,[-3,-1]],[5,4])
        np.testing.assert_allclose(v[2][0,[-3,-1]],0,atol=1e-12)

    def test_vehicle_effect(self):
        ids=np.array([8,1,8,3,1])
        x=np.array([5,2,1,9,4])
        np.testing.assert_allclose(within(ids,x),[2,-1,-2,0,1])
        np.testing.assert_allclose(within(ids,x+ids),within(ids,x))

    def test_switch(self):
        ids=np.array([8,1,8,8,1,5])
        r=np.array([1,2,1,2,0,1])
        x=np.array([4,5,8,2,0,2])[:,None]
        X,Y=paired(ids,r,x,x)
        np.testing.assert_allclose(X,[[4.]])
        np.testing.assert_allclose(Y,[[2.]])
        np.testing.assert_allclose(paired(ids,r,x,x+ids[:,None])[1],Y)
        frame=pd.DataFrame(dict(id=ids,r=r,gap=x.ravel()))
        self.assertEqual(contrast(frame).to_dict(),{8:4.})

    def test_shuffle(self):
        rng=np.random.default_rng(15)
        r=np.tile([0,2,1,1,2,0,0],7)
        ids=np.arange(len(r))%5
        p=within_shuffle(ids,r,rng)
        q=shuffle_groups(r,[15,34],rng)
        for seq in (p,q):
            np.testing.assert_array_equal(seq==0,r==0)
            self.assertFalse(np.array_equal(seq,r))
        for group in np.unique(ids):
            k=ids==group
            np.testing.assert_array_equal(np.sort(p[k]),np.sort(r[k]))
        np.testing.assert_array_equal(np.sort(q[:15]),np.sort(r[:15]))

    def test_roles(self):
        t=np.zeros((3,2,10))
        y=t.copy()
        t[1:,:,0:2]=[1,-1]
        y[1:]=2
        with patch('roles15.estimate_pair',return_value=dict(Clock=t,Switch=y)):
            a=roles(dict(r=np.arange(3),ids=np.zeros(3),seed=42))
        np.testing.assert_array_equal(a['Roles'][1],t[1])
        np.testing.assert_array_equal(a['Roles'][2],y[2])
        np.testing.assert_array_equal(a['Both'],y+t)
        np.testing.assert_array_equal(a['Roles']+a['ReverseRoles'],a['Both'])

    def test_time_centering(self):
        rng=np.random.default_rng(15)
        x=rng.normal(size=(38,5))
        z=rng.normal(size=(38,10))
        u=ridge(x,z-z.mean(1,keepdims=True),512)
        np.testing.assert_allclose((x@u).sum(1),0,atol=1e-12)

    def test_swap(self):
        r=np.array([0,1,1,2])
        w=np.ones((1,4))
        ell=np.tile([1.,2.,3.],(4,1))
        np.testing.assert_allclose(exchange(ell,r,w)[1]['swap_12'],0)
        ell[np.arange(4),r]-=.125
        np.testing.assert_allclose(exchange(ell,r,w)[1]['swap_12'],.125)


if __name__=='__main__':unittest.main()
