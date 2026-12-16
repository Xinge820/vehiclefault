"""Tests for the single Scania RMST decoder. No datasets, checkpoints or GPU."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/experiment'),str(ROOT)]
from scania_revision.rul import END, restricted_mean, residual_curve, event_mask
from scania_revision.horizon_loss import horizon_loss
from src.utils.lossfunction import calculate_expected_time
from scripts.lib import scania_common_neural as common
from run_deephit_scania_survival_fair import survival_to_lifetime_metrics, vehicle_features


class RulTests(unittest.TestCase):
    def test_tail_and_bounds(self):
        # Constant survival after the first bin. Conditional-on-repair
        # normalization would incorrectly return six for both .9 and .1.
        s=np.repeat(np.array([[1.],[0.],[.9],[.1]]),10,axis=1)
        np.testing.assert_allclose(restricted_mean(s),[120,6,108.6,17.4])
        np.testing.assert_array_equal(event_mask([1,120,120.01,55],[1,1,1,0]),[1,1,0,0])
        for v in ([0.],[-1.],[np.nan]):
            with self.assertRaises(ValueError):
                event_mask(v,[1])

    def test_grid_and_interpolation(self):
        x=np.array([[.8,.5,.2],[1.,1.,1.]])
        np.testing.assert_allclose(restricted_mean(x,[20,100,160]),[79,120])
        for edges in ([20,30,119],[20,20,120],[0,30,120]):
            with self.assertRaises(ValueError):
                restricted_mean(x,edges)
        for v in ([.2,.5,.8],[1.,.8,-.1],[1.,np.nan,0.]):
            with self.assertRaises(ValueError):
                restricted_mean([v],[20,40,120])

    def test_relative_clock(self):
        # Linear absolute S(t)=1-t/240. At age 60 residual S=1-u/180.
        edges=np.arange(0.,241.,12.)
        curves=np.stack([1-edges[1:]/240]*2)
        shifted=residual_curve(curves,edges[1:],[0,60])
        np.testing.assert_allclose(restricted_mean(shifted),[90,80])
        with self.assertRaises(ValueError):
            residual_curve(curves,edges[1:],[60,121])
        with self.assertRaises(ValueError):
            residual_curve(np.zeros_like(curves),edges[1:],[60,60])
        cohort=pd.DataFrame(dict(idx=[3,4],last=[60.,0.]),index=[2,1])
        forecasts={1:(999.,curves[0]),2:(999.,curves[1])}
        entries=[dict(model=k,evaluator=k) for k in ['conditional','tail']]
        with patch.object(common,'predict',return_value=(forecasts,edges)):
            result=common.random_rul(entries,ROOT,ROOT,cohort,'cpu')
        for row in result.values():
            np.testing.assert_allclose(row,[80,90])

    def test_training_and_inference(self):
        for edges in [END,[5.,17.,50.,120.]]:
            grid=torch.tensor(edges,dtype=torch.float64)
            z=torch.linspace(-8,6,4*len(edges),dtype=torch.float64).reshape(4,-1).requires_grad_()
            parts=horizon_loss(z,torch.tensor([1.,120.,122.,70.]),torch.tensor([1,1,1,0],dtype=torch.bool),grid)
            centers=(grid+torch.cat((grid.new_zeros(1),grid[:-1])))/2
            decoded=calculate_expected_time(z,centers,T_max=120.)
            torch.testing.assert_close(parts.capped_time,decoded)
            torch.testing.assert_close(torch.autograd.grad(parts.capped_time.sum(),z)[0],
                                       torch.autograd.grad(decoded.sum(),z)[0])
            s=torch.sigmoid(-z).cumprod(1).detach().numpy()
            np.testing.assert_allclose(restricted_mean(s,edges),decoded.detach().numpy(),atol=1e-12)
            with self.assertRaises(TypeError):
                calculate_expected_time(z,centers)

    def test_absolute_deephit_diagnostic(self):
        edges=np.arange(0.,241.,12.)
        vehicles=[dict(vid=i,seq=np.ones((1,2)),repair_flag=1,tte=t,time_raw=[120.])
                  for i,t in enumerate([240.,240.1])]
        batch=vehicle_features(vehicles,None,edges,'last_tab')
        np.testing.assert_array_equal(batch['event'],[1,0])
        d=dict(time=np.array([90.,120.,180.,181.,195.]),event=np.array([1,0,1,1,1]),
               last_ts=np.array([60.,60.,60.,60.,175.]))
        curves=np.stack([1-edges[1:]/240]*5)
        out=survival_to_lifetime_metrics(curves,d,edges)
        self.assertFalse(any(k.endswith(('_A','_B')) for k in out))
        self.assertEqual(out['rul_events'],2)
        self.assertEqual(out['rul_unsupported'],1)
        self.assertTrue(np.isnan(out['rmst120'][-1]))
        self.assertAlmostEqual(out['rul_mae'],45.)
        d['event'][:]=0
        self.assertIsNone(survival_to_lifetime_metrics(curves,d,edges)['rul_rmse'])


if __name__=='__main__':
    unittest.main()
