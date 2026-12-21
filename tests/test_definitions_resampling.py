"""Resampling, the Prewitt operator and histogram drawings, against what they reproduce
exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from _images import double_image, doubles

from morpha import DoubleImage, GlobalException
from morpha.algorithms.geometric import Resample
from morpha.algorithms.histogram import Histogram2Image
from morpha.algorithms.linear import Prewitt

F = np.random.default_rng(3).random((7, 9))
METHODS = [Resample.NEAREST_NEIGHBOR, Resample.BILINEAR, Resample.BICUBIC]


@pytest.mark.parametrize("method", METHODS)
def test_a_ratio_of_one_changes_nothing(method):
    out = Resample.invoke(double_image(F), 1.0, 1.0, method)
    np.testing.assert_allclose(doubles(out), F, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_doubling_keeps_the_samples(method):
    out = doubles(Resample.invoke(double_image(F), 2.0, 2.0, method))
    assert out.shape == (14, 18)
    np.testing.assert_allclose(out[::2, ::2], F, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", [Resample.BILINEAR, Resample.BICUBIC])
def test_a_ramp_stays_a_ramp(method):
    y, x = np.mgrid[0:8, 0:10]
    ramp = (2.0 * x + 3.0 * y) / 50.0
    out = doubles(Resample.invoke(double_image(ramp), 2.0, 2.0, method))
    yy, xx = np.mgrid[0:16, 0:20] / 2.0
    # Away from the edges, where samples are repeated.
    np.testing.assert_allclose(
        out[2:-4, 2:-4], ((2.0 * xx + 3.0 * yy) / 50.0)[2:-4, 2:-4], rtol=0, atol=1e-12
    )


def test_resample_rejects_bad_arguments():
    image = DoubleImage(4, 4)
    for ratios, method in (((0.0, 1.0), 0), ((1.0, -1.0), 0), ((1.0, 1.0), 3), ((0.1, 1.0), 0)):
        with pytest.raises(GlobalException):
            Resample.invoke(image, *ratios, method)


def stretched(a: np.ndarray) -> np.ndarray:
    return (a - a.min()) / (a.max() - a.min())


def gradients(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right minus left and below minus above, summed over three rows or columns."""
    p = np.pad(a, 1, mode="reflect")
    gx = sum(
        p[1 + d : p.shape[0] - 1 + d, 2:] - p[1 + d : p.shape[0] - 1 + d, :-2] for d in (-1, 0, 1)
    )
    gy = sum(
        p[2:, 1 + d : p.shape[1] - 1 + d] - p[:-2, 1 + d : p.shape[1] - 1 + d] for d in (-1, 0, 1)
    )
    return gx, gy


@pytest.mark.parametrize("kind", [Prewitt.GX, Prewitt.GY, Prewitt.GRAD, Prewitt.THETA])
def test_prewitt(kind):
    gx, gy = gradients(F)
    expected = [gx, gy, np.hypot(gx, gy), np.arctan2(gy, gx)][kind]
    out = doubles(Prewitt.invoke(double_image(F), kind))
    np.testing.assert_allclose(out, stretched(expected), rtol=0, atol=1e-9)


def test_histogram_bars_rise_from_the_bottom():
    histogram = np.zeros(512)
    histogram[0], histogram[1], histogram[256 + 2] = 1.0, 0.25, 7.0
    drawing = Histogram2Image.invoke(list(histogram)).to_numpy()
    heights = np.zeros((256, 2), int)
    heights[0, 0], heights[1, 0], heights[2, 1] = 256, 64, 256
    rows = np.arange(256)[:, None, None]
    np.testing.assert_array_equal(drawing, rows >= 256 - heights[None])
