"""The fast epoch fit, pink noise and data cleaning give what the straightforward versions give.

The references below are the previous implementations, kept as the definition of the results.
"""
import numpy
import pytest

from foldedleastsquares import tls_constants
from foldedleastsquares.core import fold
from foldedleastsquares.helpers import cleaned_array
from foldedleastsquares.stats import pink_noise
from foldedleastsquares.template_generator.default_transit_template_generator import DefaultTransitTemplateGenerator


def _reference_T0_fit(signal, depth, t, y, period, T0_fit_margin):
    dur = len(signal)
    scale = tls_constants.SIGNAL_DEPTH / (1 - depth) if depth >= 0 else tls_constants.SIGNAL_DEPTH / (1 + depth)
    signal = [1 - ((1 - value) / scale) if value <= 1 else 1 + ((value - 1) / scale) for value in signal]
    points = len(y) if T0_fit_margin == 0 else min(int(len(y) / (T0_fit_margin * dur)), len(y))
    lowest, best = float("inf"), 0
    for Tx in numpy.linspace(numpy.min(t), numpy.min(t) + period, points):
        flux = y[numpy.argsort(fold(time=t, period=period, T0=Tx), kind="mergesort")]
        roll = int(dur / 2) + 1
        flux = numpy.concatenate([flux[-roll:], flux[:-roll]])
        dy = numpy.concatenate([flux[-roll:], flux[:-roll]])
        residuals = numpy.sum((flux[:dur] - signal) ** 2 / dy[:dur] ** 2) \
            + numpy.sum((flux[dur:] - 1) ** 2 / dy[dur:] ** 2)
        if residuals < lowest:
            lowest, best = residuals, Tx
    return best


@pytest.mark.parametrize("seed", range(12))
def test_epoch_fit_matches_the_reference(seed):
    random = numpy.random.default_rng(seed)
    t = numpy.arange(1.0, random.uniform(20, 60), random.choice([0.0104, 0.0208]))
    if seed % 3 == 1:
        t = t[(t < 8) | (t > 15)]  # a gap
    if seed % 3 == 2:
        t = numpy.sort(random.choice(t, len(t) * 2 // 3, replace=False))  # irregular sampling
    period = random.uniform(1.0, 9.0)
    y = 1 + random.normal(0, 5e-4, t.size)
    depth = random.choice([0.0, 0.002, 0.01])  # without and with a transit
    y[numpy.abs((t - random.uniform(1, 1 + period)) % period) < 0.12] -= depth
    dur = int(random.integers(8, 60))
    signal = 1 - 0.5 * numpy.sin(numpy.linspace(0.1, numpy.pi - 0.1, dur))
    margin = [0, 0.01, 0.05, 0.125][seed % 4]
    fitted_depth = 1 - max(depth, 0.001)

    found = DefaultTransitTemplateGenerator().final_T0_fit(
        signal, fitted_depth, t, y, numpy.ones_like(y), period, margin, False)

    assert found == _reference_T0_fit(signal, fitted_depth, t, y, period, margin)


@pytest.mark.parametrize("size, width", [(500, 1), (500, 7), (3000, 120), (50, 50)])
def test_pink_noise_matches_the_reference(size, width):
    data = 1 + numpy.random.default_rng(size + width).normal(0, 1e-3, size)
    datapoints = size - width + 1
    reference = sum(numpy.std(data[i:i + width]) / width ** 0.5 for i in range(datapoints)) / datapoints

    assert pink_noise(data, width) == pytest.approx(reference, rel=1e-9)


@pytest.mark.parametrize("width", [0, 11])
def test_pink_noise_without_a_complete_window_is_not_a_number(width):
    assert numpy.isnan(pink_noise(numpy.ones(10), width))


def test_cleaned_array_drops_every_invalid_value():
    invalid = [None, numpy.nan, numpy.inf, -numpy.inf, 0.0, -1.0]
    good = [1.0, 2.0, 3.0]
    t = good + invalid + good + good
    y = good + good + good + invalid + good
    dy = good + good + good + good + good + good + good

    clean_t, clean_y = cleaned_array(t, y[:len(t)])
    keep = [a is not None and b is not None and 0 < a < numpy.inf and 0 < b < numpy.inf for a, b in zip(t, y)]
    numpy.testing.assert_array_equal(clean_t, [a for a, k in zip(t, keep) if k])
    numpy.testing.assert_array_equal(clean_y, [b for b, k in zip(y, keep) if k])
    assert len(cleaned_array(t, y[:len(t)], dy[:len(t)])) == 3


def test_cleaned_array_drops_masked_values():
    t = numpy.ma.array([1.0, 2.0, 3.0, 4.0], mask=[False, True, False, False])
    y = numpy.ma.array([1.0, 1.0, 1.0, 1.0], mask=[False, False, True, False])

    clean_t, clean_y = cleaned_array(t, y)

    numpy.testing.assert_array_equal(clean_t, [1.0, 4.0])
    numpy.testing.assert_array_equal(clean_y, [1.0, 1.0])
