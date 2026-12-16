"""Small CPU checks independent of real vehicles and the archived test outcomes."""
import unittest
import torch
import numpy as np
from fit_setting import logits, partial, risk_set, decode, selection
from survival_models import cox_loss, pmf_survival


class TestSetting(unittest.TestCase):
    def test_pmf_to_risk_and_both_times(self):
        torch.manual_seed(12)
        z = torch.randn(18, 51)
        edges = np.linspace(0, 510.001, 51)
        a, S, b = decode(logits(z), edges)
        torch.testing.assert_close(S.double(), pmf_survival(z), atol=5e-7, rtol=1e-6)
        centers = torch.tensor((edges[1:]+edges[:-1])/2).float()
        p = z.softmax(1)
        torch.testing.assert_close(-a, (p[:, :-1]@centers)/p[:, :-1].sum(1))
        torch.testing.assert_close(b, p[:, :-1]@centers+p[:, -1]*edges[-1])

    def test_cox_repeated_draws_and_ties(self):
        d = dict(t=torch.tensor([10., 5., 4., 5.]), e=torch.tensor([True, True, False, False]),
                 s=torch.arange(4).double().requires_grad_())
        idx = torch.tensor([2, 1, 3, 0, 1])
        faster = partial(*risk_set(d, idx))
        reference = cox_loss(d['s'][idx], d['t'][idx], d['e'][idx])
        torch.testing.assert_close(faster, reference)
        g = [torch.autograd.grad(v, d['s'])[0] for v in (faster, reference)]
        torch.testing.assert_close(*g)

    def test_selection_ties(self):
        d = dict(edges=np.arange(51.), time=np.arange(3532), event=np.arange(3532)%10 == 0)
        self.assertEqual(selection(torch.zeros(3532, 50), d), .5)


if __name__ == '__main__':
    unittest.main()
