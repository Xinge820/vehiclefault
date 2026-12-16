"""Run with python -m unittest -v test_schedule in this folder."""
import unittest
import pandas as pd
import numpy as np
from schedule import planned,prefix,label,AGES

class LandmarkTest(unittest.TestCase):
    def setUp(self):
        self.ages=planned(range(8),'fixed100')
        self.x=pd.DataFrame([(i,t) for i in range(8) for t in [1,8,50,98.6,190]],
                            columns=['vehicle_id','time_step'])
        self.y=pd.DataFrame(dict(Y=[100,100,205.8,205.8,220,220.2,210,130],event=[1,0,1,0,1,1,1,0]))

    def test_boundaries(self):
        x=self.x.copy()
        x.loc[(x.vehicle_id==4)&(x.time_step==98.6),'time_step']=100
        x=x[~((x.vehicle_id==6)&(x.time_step>50))]
        x=x[~((x.vehicle_id==7)&(x.time_step>100))]
        a,b=label(self.ages,x,self.y)
        self.assertEqual(a.loc[0,'status'],'already_repaired')
        self.assertEqual(a.loc[1,'status'],'followup_ended')
        self.assertEqual(a.loc[6,'status'],'short_history')
        self.assertEqual(b.loc[7,'U'],30)  # No later sensor record required.
        self.assertEqual(b.loc[4,'last'],100)
        self.assertEqual(b.loc[4,'D'],1)
        self.assertEqual(b.loc[5,'D'],0)
        self.assertEqual(b.loc[5,'Y_star'],120)
        self.assertEqual(b.loc[5,'event'],1)
        self.assertEqual(b.loc[2,'U'],105.8)
        self.assertEqual(b.loc[3,'U'],105.8)
        self.assertEqual(b.loc[3,'D'],0)

    def test_assignment(self):
        a=planned(range(100),'scheduled')
        self.assertEqual(set(a),set(AGES))
        pd.testing.assert_series_equal(a,planned(reversed(range(100)),'scheduled'))
        pd.testing.assert_series_equal(a.iloc[7:16],planned(range(7,16),'scheduled'))
        short=self.x[self.x.time_step<100]
        ages=planned(range(8),'scheduled')
        pd.testing.assert_frame_equal(prefix(self.x,ages),prefix(short,ages))
        new_y=self.y.assign(event=1-self.y.event,Y=self.y.Y+200)
        changed,_=label(ages,self.x,new_y)
        original,_=label(ages,short,self.y)
        pd.testing.assert_frame_equal(original[['age','last','n']],changed[['age','last','n']])

    def test_ineligible_never_redrawn(self):
        a=planned(range(8),'scheduled')
        ended=self.y.assign(Y=a.to_numpy())
        audit,b=label(a,self.x,ended)
        self.assertTrue(b.empty)
        np.testing.assert_array_equal(audit.age,a)

if __name__=='__main__': unittest.main()
