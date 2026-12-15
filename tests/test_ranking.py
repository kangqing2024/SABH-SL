import unittest
import numpy as np
import torch
from sabre_sl.train import signed_axis_score
from sabre_sl.metrics import pairs, compute_internal_metrics


class RankingTests(unittest.TestCase):
    def test_signed_score(self):
        a = torch.tensor([[1.0, 2.0, 3.0]])
        b = torch.tensor([[2.0, 4.0, 5.0]])
        self.assertEqual(signed_axis_score(a, b, 1.0, 1).item(), -3.0)
        self.assertTrue(
            torch.equal(
                signed_axis_score(a, b, 1.0, 1), signed_axis_score(b, a, 1.0, 1)
            )
        )

    def test_query_orientation(self):
        split = dict(
            test_pos=np.array([[1, 2]]),
            test_neg=np.array([[2, 3]]),
            test_cold=np.array([2]),
        )
        x, y = pairs(split, "test", True)
        np.testing.assert_array_equal(x, [[2, 1], [2, 3]])
        np.testing.assert_array_equal(y, [1, 0])
        split["test_cold"] = np.array([1, 2])
        with self.assertRaises(ValueError):
            pairs(split, "test", True)

    def test_perfect_ranking(self):
        m = compute_internal_metrics(
            np.arange(11) == 0,
            -np.arange(11),
            np.zeros(11),
            np.arange(1, 12),
            np.array([[1, 2]]),
        )
        self.assertEqual(m["AP"], 1)
        self.assertEqual(m["P10"], 0.1)
