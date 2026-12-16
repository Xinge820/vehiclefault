"""Run the project TimesNet and its validation procedure on synthetic CPU inputs."""
import unittest
import torch
import numpy as np
from timesnet_b3 import NAME, rot, validation_periods

class TestTimesNet(unittest.TestCase):
    def test_single_and_batched(self):
        torch.manual_seed(42)
        net = rot.base.model_for(NAME, 202).eval()
        x = torch.randn(12, 32, 202)
        m = torch.arange(32)[None, :] < torch.arange(9, 21)[:, None]
        tr = (x[:8], m[:8])
        with torch.no_grad(), validation_periods(net, tr, NAME) as periods:
            self.assertEqual(len(periods), 2)
            z = net(x[8:], padding_mask=m[8:])['hazard_logits']
            solo = net(x[8:9], padding_mask=m[8:9])['hazard_logits']
            self.assertEqual(z.shape, (4, 10))
            torch.testing.assert_close(z[:1], solo, rtol=1e-5, atol=1e-5)
            other = x[8:].clone()
            other[~m[8:]] = 100
            torch.testing.assert_close(z, net(other, padding_mask=m[8:])['hazard_logits'])

    def test_horizon_boundary(self):
        grid = torch.arange(12., 121., 12.)
        logit = torch.zeros(4, 10, requires_grad=True)
        parts = rot.horizon_loss(logit, torch.tensor([12., 12., 120., 121.]),
                                 torch.tensor([True, False, True, True]), grid)
        self.assertAlmostEqual(parts.nll.item(), 22 * np.log(2) / 4, places=5)
        parts.nll.backward()
        self.assertLess(float(logit.grad[0, 0]), 0)
        self.assertGreater(float(logit.grad[1, 0]), 0)
        self.assertLess(float(logit.grad[2, -1]), 0)
        self.assertGreater(float(logit.grad[3, -1]), 0)

if __name__ == '__main__':
    unittest.main()
