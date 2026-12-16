"""No external vehicles, weights or GPU required."""
import unittest
import torch
from .batches import prepare, aligned
import numpy as np
import pandas as pd

from .history import COUNTER_COLS, HIST_GROUPS, ShapeTeacher, history, summarize


def sample():
    rng = np.random.default_rng(82)
    records = []
    for i in range(40):
        readings = {'vehicle_id': i, 'time_step': np.arange(1, 23, dtype=float)}
        for cols in HIST_GROUPS.values():
            for col in cols:
                readings[col] = rng.integers(1, 100, 22).cumsum()
        for col in COUNTER_COLS:
            readings[col] = rng.integers(1, 100, 22).cumsum()
        records.append(pd.DataFrame(readings))
    return pd.concat(records, ignore_index=True)


class TestHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = sample()
        train = history(cls.raw, np.arange(32), np.full(32, 20.))
        cls.teacher = ShapeTeacher().fit(train)

    def test_future_removal_and_order(self):
        ids = np.array([37, 33, 36])
        age = np.array([16., 20., 5.])
        a = history(self.raw, ids, age)
        prefix = self.raw[self.raw.time_step <= self.raw.vehicle_id.map(pd.Series(age, index=ids))]
        b = history(prefix.sample(frac=1, random_state=2), ids[::-1], age[::-1])
        for mode, width in [('parts', 10), ('score', 3)]:
            x, t = self.teacher.transform(a, mode)
            xx, tt = self.teacher.transform(b, mode)
            np.testing.assert_array_equal(x, xx[::-1])
            np.testing.assert_array_equal(t, tt[::-1])
            self.assertEqual(x.shape, (3, width))
            self.assertTrue(np.isfinite(x).all())

    def test_cache_checks_both_keys(self):
        def row(ids, age):
            return dict(id=ids, age=age, patch=(torch.zeros(len(ids)), torch.ones(len(ids))))

        rows = dict(train0=row(np.arange(32), np.full(32, 20.)), plan=row([38, 36], [17., 13.]))
        _, cache = prepare(self.raw, rows)
        ctx, t = aligned(rows['plan'], cache['plan'])
        self.assertEqual(ctx.shape, (2, 10))
        self.assertEqual(t.dtype, torch.long)
        with self.assertRaises(ValueError):
            aligned(row([38, 36], [17., 14.]), cache['plan'])
        with self.assertRaises(ValueError):
            aligned(row([36, 38], [17., 13.]), cache['plan'])

    def test_fallback_and_rejections(self):
        d = history(self.raw, [36], [4.])
        x, t = self.teacher.transform(d)
        self.assertEqual(t.item(), 0)
        np.testing.assert_array_equal(x[0], [0] * 9 + [1])
        with self.assertRaises(ValueError):
            history(self.raw, [36], [3.])
        with self.assertRaises(ValueError):
            history(self.raw, [36, 36], [5., 10.])
        with self.assertRaises(ValueError):
            history(pd.concat([self.raw, self.raw]), [36], [10.])

    def test_same_rate_variation_different_shape(self):
        raw = self.raw.loc[self.raw.vehicle_id.isin([0, 1]) & (self.raw.time_step <= 5)].copy()
        # Equal total variation and denominator. One trajectory returns to its starting point.
        for col in COUNTER_COLS:
            raw[col] = np.cumsum([0, 1, 2, 3, 4, 0, 1.75, 3.25, 2.5, 1.75])
        y = summarize(raw, np.arange(10).reshape(2, 5))
        self.assertAlmostEqual(y[0, 3], y[1, 3])
        np.testing.assert_allclose(y[:, 2], [1., 0.])


if __name__ == '__main__':
    unittest.main()
