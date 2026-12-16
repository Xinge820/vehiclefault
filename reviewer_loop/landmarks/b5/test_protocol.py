"""CPU checks for vehicle-wise scheduling and linked bootstrap, without data files."""
import unittest
import numpy as np
from phase import phase, partition
from score_grid import a, paired_weights

class TestCalendar(unittest.TestCase):
    def test_every_eligible_pair_once(self):
        roster=np.arange(101)
        ids=[roster,roster[1::2],roster[:73],roster[15:]]
        blocks=partition(ids)
        actual=[]
        for e in range(4):
            seen=set()
            for j,vehicles in enumerate(ids):
                for vehicle in vehicles[blocks[j][e]]:
                    self.assertEqual((e+phase(vehicle))%4,j)
                    self.assertNotIn(vehicle,seen)
                    seen.add(vehicle)
                    actual.append((vehicle,j))
        self.assertCountEqual(actual,[(vehicle,j) for j,v in enumerate(ids) for vehicle in v])

    def test_phase_not_affected_by_other_rows(self):
        rosters=[np.arange(80)]*4
        other=[np.arange(60,10,-1),np.array([55]),np.arange(80),np.arange(65)]
        for ids in (rosters,other):
            groups=partition(ids)
            for slot in range(4):
                for j,ids_j in enumerate(ids):
                    self.assertEqual(55 in ids_j[groups[j][slot]],(slot+phase(55))%4==j)

    def test_bootstrap_reuses_car_counts(self):
        data={'x':{'id':np.array([4,6,1])},'y':{'id':np.array([6,5,4])}}
        w=paired_weights(data)
        np.testing.assert_array_equal(w['x'][:,[0,1]],w['y'][:,[2,0]])
        self.assertTrue(np.all(w['x'].sum(1)+w['y'][:,1]==4))

    def test_weighted_c_equals_explicit_duplicates(self):
        u=np.array([2.,3.,6.,128.,160.])
        e=np.array([1,0,1,0,0],bool)
        risk=np.array([1.,2.,2.,1.,0.])
        w=np.array([[1,2,1,0,1],[2,0,2,1,1],[1,2,0,0,0]],dtype='f')
        result=a.boot([risk],u,e,120,w)[1]
        for row,score in zip(w,result):
            ix=np.repeat(np.arange(len(u)),row.astype(int))
            self.assertAlmostEqual(score,a.simple(risk[ix],u[ix],e[ix]))

if __name__=='__main__': unittest.main()
