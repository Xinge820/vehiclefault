"""Synthetic checks for the shared write, known bins, and within-band training."""
import unittest
from matched19 import *
from contrast19 import selective


class Tests(unittest.TestCase):
    def test_selective(self):
        x=np.array([[4.,0.],[0.,1.],[1.,0.],[0.,4.]])
        m=np.arange(4)<2
        P=selective(x,m,~m)
        self.assertEqual(P.shape,(2,1))
        np.testing.assert_allclose(P@P.T,np.diag([1.,0.]),atol=1e-9)

    def test_channel(self):
        rng=np.random.default_rng(47)
        W=rng.normal(size=(40,5))
        B=rng.normal(size=(3,40,3))
        q=channel(W,B)
        np.testing.assert_allclose(q@np.column_stack([W,*B]),0,atol=1e-10)
        M=rng.normal(size=(40,66))
        b=rng.normal(size=40)
        h=rng.normal(size=(20,66))
        v=rng.normal(size=66)
        st={'3.weight':torch.tensor(M),'3.bias':torch.tensor(b)}
        st=install(st,q,v,.3)
        y=h@st['3.weight'].numpy().T+st['3.bias'].numpy()
        np.testing.assert_allclose(y@q*.3,h@v,atol=1e-5)
        np.testing.assert_allclose(y@W,(h@M.T+b)@W,atol=1e-5)

    def test_known(self):
        z=np.full((5,10),-2.)
        u=np.array([5,12,13,121,120])
        e=np.array([False,False,True,True,True])
        g,h=terms(u,e,z)
        self.assertEqual(g[0],0)
        self.assertEqual(h[0],0)
        np.testing.assert_allclose(g,(nll(u,e,z-1e-5)-nll(u,e,z+1e-5))/2e-5,atol=1e-9)

    def test_sets(self):
        d=dict(id=np.arange(9),n=np.array([13,18,13,19,25,14,15,19,19]),
               schedule=np.array([0,0,0,0,0,1,0,0,0]),u=np.array([12,13,12,50,80,90,3,60,121]),
               event=np.array([1,0,0,1,1,1,0,0,1],bool))
        pairs=lambda late:[(j,v.tolist()) for j,v in risk_sets(d,late)]
        self.assertEqual(pairs(False),[(0,[1]),(3,[7,8])])
        self.assertEqual(pairs(True),[(3,[7,8])])
        x=np.arange(9.)[:,None]
        g,H,count=objective(d,np.zeros((9,10)),x,False)
        self.assertEqual(count,2)
        np.testing.assert_allclose(g,[-3.5])
        np.testing.assert_allclose(H,[[.25+14/3]])


if __name__=='__main__':unittest.main()
