import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sphere_detector.detect import Scatter2d


class BinStatsTest(unittest.TestCase):
    def test_large_offset_with_small_spread(self):
        indices = jnp.zeros((4, 2), dtype=jnp.int32)
        values = jnp.asarray([100000000, 100000008, 100000016, 100000024], dtype=jnp.float32)
        scatter = Scatter2d((2, 2), indices)
        counts = scatter.scatter('add', 1, 0)
        summary = jax.jit(scatter.stat)(values, counts).summary(counts)
        self.assertAlmostEqual(float(summary.var[0, 0]),
                               float(np.var(np.asarray(values, dtype=np.float64), ddof=1)),
                               delta=0.01)

    def test_scatter_and_two_pyramid_merges_preserve_sample_variance(self):
        # Repeated destinations, empty bins, an out-of-bounds sample, and a
        # large offset make the old raw-moment variance lose precision.
        indices = np.array([[1, 1], [1, 1], [1, 2], [2, 1], [2, 2],
                            [4, 4], [8, 8], [9, 9]], dtype=np.int32)
        values = np.array([10000, 10001, 10002, 10003, 10004,
                           10006, 9999, 50000], dtype=np.float32)

        @jax.jit
        def accumulate(values):
            scatter = Scatter2d((9, 9), jnp.asarray(indices))
            counts = scatter.scatter('add', 1, 0)
            stat = scatter.stat(values, counts)
            first = stat.merge(jnp.array([1, 1]), counts)
            shifted = jax.lax.dynamic_slice(counts, (1, 1), (8, 8))
            first_counts = jax.lax.reduce_window(
                shifted, 0, jax.lax.add, (2, 2), (2, 2), 'VALID')
            second = first.merge(jnp.array([0, 0]), first_counts)
            return stat.summary(counts), first.summary(first_counts), second.summary(
                jax.lax.reduce_window(first_counts[:3, :3], 0, jax.lax.add,
                                      (2, 2), (2, 2), 'VALID'))

        base, first, second = accumulate(jnp.asarray(values))
        self.assertAlmostEqual(float(base.mean[1, 1]), 10000.5, places=4)
        self.assertAlmostEqual(float(base.var[1, 1]), 0.5, places=5)
        self.assertTrue(np.isnan(float(base.mean[0, 0])))
        self.assertTrue(np.isnan(float(base.var[0, 0])))
        self.assertTrue(np.isnan(float(base.var[1, 2])))
        self.assertAlmostEqual(float(first.var[0, 0]), 2.5, places=4)
        expected = np.var(values[:6].astype(np.float64), ddof=1)
        self.assertAlmostEqual(float(second.var[0, 0]), expected, delta=0.01)


if __name__ == '__main__':
    unittest.main()
