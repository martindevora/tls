from __future__ import division, print_function
import unittest

import pytest

import numpy

from foldedleastsquares import transitleastsquares
from foldedleastsquares.main import period_chunk_size


class TestPool(unittest.TestCase):
    @staticmethod
    def _light_curve():
        rng = numpy.random.default_rng(3)
        t = numpy.arange(0, 30, 10 / 1440.0)
        y = 1 + rng.normal(0, 5e-4, t.size)
        y[((t - 2.3) % 4.7) < 0.1] -= 2e-3
        return t, y

    def _power(self, use_threads):
        t, y = self._light_curve()
        return transitleastsquares(t, y).power(
            period_min=1.0, period_max=10.0, use_threads=use_threads, show_progress_bar=False,
            R_star=1.0, R_star_min=0.9, R_star_max=1.1, M_star=1.0, M_star_min=0.9, M_star_max=1.1,
            u=(0.4, 0.3), oversampling_factor=2, duration_grid_step=1.1)

    @pytest.mark.integration
    def test_workers_give_the_same_result_as_one_process(self):
        serial = self._power(1)
        for workers in (2, 3):
            parallel = self._power(workers)
            self.assertTrue(numpy.array_equal(serial.periods, parallel.periods))
            self.assertTrue(numpy.allclose(serial.power, parallel.power, rtol=0, atol=1e-12))
            self.assertEqual(serial.period, parallel.period)
            self.assertEqual(serial.SDE, parallel.SDE)
            self.assertEqual(serial.T0, parallel.T0)
        self.assertAlmostEqual(serial.period, 4.7, delta=0.05)

    def test_chunk_size(self):
        self.assertEqual(1, period_chunk_size(10, 4))
        self.assertEqual(1, period_chunk_size(0, 4))
        self.assertEqual(14, period_chunk_size(1864, 8))
        self.assertEqual(16, period_chunk_size(4229, 8))
        self.assertEqual(16, period_chunk_size(100000, 2))
        self.assertEqual(16, period_chunk_size(21505, 4))


if __name__ == "__main__":
    unittest.main()
