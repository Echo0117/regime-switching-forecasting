import unittest

import numpy as np

from experiments.generate_task3_uq import (
    _common_evaluation_mask,
    _load_true_test_regimes,
)
from experiments.utils.acp_utils import (
    AdaptiveBOA,
    conformal_quantile,
    run_agaci_boa,
)


class ConformalQuantileTests(unittest.TestCase):
    def test_uses_exact_finite_sample_order_statistic(self):
        residuals = np.arange(10, dtype=float)
        self.assertEqual(conformal_quantile(residuals, alpha=0.1), 9.0)


class AggregationTests(unittest.TestCase):
    """The AgACI aggregator: second-order BOA under pinball loss."""

    def test_pinball_loss_weights_distinguish_same_side_experts(self):
        # Target 0.0, three experts that all under-predict.  Under the pinball
        # loss at tau=0.05 the closest expert (-1.0) must win the weight mass.
        aggregator = AdaptiveBOA(3)
        experts = np.array([-3.0, -2.0, -1.0])
        for _ in range(20):
            aggregator.update(0.0, experts, tau=0.05)
        weights = aggregator.weights
        self.assertEqual(int(np.argmax(weights)), 2)
        self.assertGreater(weights[2], weights[0])

    def test_weights_stay_on_the_simplex(self):
        aggregator = AdaptiveBOA(4)
        experts = np.array([-2.0, -1.0, 1.0, 2.0])
        for outcome in np.linspace(-1.0, 1.0, 25):
            aggregator.update(float(outcome), experts, tau=0.95)
            self.assertAlmostEqual(float(np.sum(aggregator.weights)), 1.0, places=10)
            self.assertTrue(np.all(aggregator.weights >= 0.0))

    def test_run_agaci_boa_aggregates_bounds_independently(self):
        lower = np.array([[-3.0, -3.0], [-2.0, -2.0], [-1.0, -1.0]])
        upper = -lower
        result = run_agaci_boa(lower, upper, np.zeros(2), alpha=0.1)
        np.testing.assert_array_less(result['lower'], result['upper'])


class EvaluationSupportTests(unittest.TestCase):
    def test_all_methods_share_one_post_calibration_mask(self):
        intervals = {
            'A': (np.array([np.nan, 0.0, 0.0]), np.array([np.nan, 1.0, 1.0])),
            'B': (np.array([0.0, 0.0, np.nan]), np.array([1.0, 1.0, np.nan])),
        }
        np.testing.assert_array_equal(
            _common_evaluation_mask(intervals, test_len=3, start=1),
            np.array([False, True, False]),
        )

    def test_toy_switch_metrics_use_known_24_switches(self):
        labels = _load_true_test_regimes('Toy', test_len=500)
        self.assertIsNotNone(labels)
        self.assertEqual(int(np.sum(np.diff(labels) != 0)), 24)


if __name__ == '__main__':
    unittest.main()
