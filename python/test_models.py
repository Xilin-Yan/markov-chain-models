"""Run from the repository root with python3 -m unittest discover -s python."""

import unittest

import chains
import pools
import sampler


class PosteriorTests(unittest.TestCase):
    def test_likelihood_uses_every_transition(self):
        pairs = [((1, 2, 3), (4, 5, 6)), ((4, 5, 6), (2, 0, 3))]
        # At the prior mean only the squared residuals contribute.
        expected = -0.5 * (3.5**2 + 4**2 + 4.5**2 + 2.5**2)
        self.assertAlmostEqual(sampler.log_target((0.5,) * 3, pairs), expected)

    def test_sampler_against_conjugate_posterior(self):
        result = sampler.fit(sampler.simulate())
        self.assertEqual(len(result.draws), 900)
        self.assertTrue(0 < result.acceptance < 1)
        for _, estimate, exact, sd, exact_sd, low, high in sampler.summary(result):
            self.assertLess(abs(estimate - exact), 0.15 * exact_sd)
            self.assertLess(abs(sd / exact_sd - 1), 0.15)
            self.assertLess(low, exact)
            self.assertGreater(high, exact)

    def test_rejections_are_recorded(self):
        result = sampler.fit(sampler.simulate(), iterations=100, burn=0, thin=1)
        moves = sum(a != b for a, b in zip([(0.5,) * 3] + result.draws, result.draws))
        self.assertEqual(len(result.draws), 100)
        self.assertEqual(moves / 100, result.acceptance)
        self.assertLess(moves, 100)

    def test_invalid_schedule(self):
        with self.assertRaises(ValueError):
            sampler.fit(sampler.simulate(), iterations=10, burn=10)


class PoolTests(unittest.TestCase):
    def test_direction_and_mass_balance(self):
        self.assertEqual(pools.derivative((10, 0, 0), (0.3, 0, 0, 0, 0, 0)), (-3, 3, 0))
        for row in pools.trajectory():
            self.assertAlmostEqual(sum(row), sum(pools.INITIAL))
            self.assertGreaterEqual(min(row), 0)

    def test_time_step_refinement(self):
        for coarse, fine in zip(pools.trajectory(), pools.trajectory(substeps=8)):
            self.assertLess(max(abs(a-b) for a, b in zip(coarse, fine)), 1e-4)

    def test_rate_posterior(self):
        data = pools.observations()
        grid = pools.posterior_grid(data)
        self.assertAlmostEqual(sum(p for _, p in grid), 1)
        estimate, lower, upper = pools.summarize(grid)
        self.assertTrue(lower < pools.RATES[0] < upper)
        coarser = pools.summarize(pools.posterior_grid(data, cells=400))[0]
        self.assertLess(abs(estimate - coarser), 1e-5)


class ChainTests(unittest.TestCase):
    def test_market_forecast(self):
        result = chains.market_forecast()
        for row in result.transition:
            self.assertAlmostEqual(sum(row), 1)
        for actual, expected in [
            (result.september, (0.27, 0.19, 0.54)),
            (result.december, (0.23191168, 0.16981504, 0.59827328)),
            (result.stationary, (7/32, 5/32, 20/32))
        ]:
            for a, b in zip(actual, expected):
                self.assertAlmostEqual(a, b, places=10)

    def test_queue_events_and_time_average(self):
        queue = chains.mm1_queue()
        self.assertEqual(queue.path[0], (0, 0))
        self.assertEqual(queue.path[-1][0], 100)
        for (t, n), (u, m) in zip(queue.path, queue.path[1:]):
            self.assertTrue(t < u and m >= 0)
            self.assertEqual(abs(n-m), 1 if u < 100 else 0)
        self.assertAlmostEqual(queue.mean_system, 5.0, delta=0.35)
        self.assertAlmostEqual(queue.utilization, 5/6, delta=0.01)

    def test_bigram_boundaries(self):
        model = chains.bigrams()
        for row in model.values():
            self.assertAlmostEqual(sum(row.values()), 1.0)
        self.assertEqual(model["<s>"], {"the": 1.0})
        self.assertEqual(model["flows"], {"</s>": 1.0})
        self.assertAlmostEqual(chains.sentence_probability("the river flows", model), 1/3)
        self.assertEqual(chains.sentence_probability("the tide bends", model), 0)


if __name__ == "__main__":
    unittest.main()
