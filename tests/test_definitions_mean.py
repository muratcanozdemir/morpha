"""The mean filter against its definition, for each way it sums a window."""

from __future__ import annotations

import numpy as np
import pytest

from morpha.algorithms.linear import MeanFilter

RNG = np.random.default_rng(7)


def mirrored(i: int, n: int) -> int:
    if n == 1:
        return 0
    j = i % (2 * n - 2)
    return j if j < n else 2 * n - 2 - j


def window_means(values: np.ndarray, size: int) -> np.ndarray:
    """The mean of each window of a ``(height, width, channels)`` array."""
    height, width = values.shape[:2]
    r = size // 2
    ys = [[mirrored(y + d, height) for d in range(-r, r + 1)] for y in range(height)]
    xs = [[mirrored(x + d, width) for d in range(-r, r + 1)] for x in range(width)]
    return np.array([[values[np.ix_(row, col)].sum((0, 1)) / size**2 for col in xs] for row in ys])


@pytest.mark.parametrize("size", [3, 7, 21])
@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (5, 1), (4, 7), (5, 4, 3)])
def test_mean_of_each_window(shape, size):
    full = (*shape, 1)[:3]
    for pixels, scale in [
        (RNG.integers(0, 256, shape).astype(np.uint8), 255),
        (RNG.random(shape) > 0.5, 1),
        (RNG.random(shape), 1),
    ]:
        want = window_means(pixels.reshape(full).astype(float) / scale, size)

        got = MeanFilter.invoke(pixels, size)

        np.testing.assert_allclose(got.reshape(full), want, rtol=0, atol=1e-12)


def test_means_of_byte_images_are_correctly_rounded():
    pixels = RNG.integers(0, 256, (9, 11)).astype(np.uint8)
    levels = window_means(pixels[..., None].astype(np.int64) * 25, 5)  # exact window sums

    got = MeanFilter.invoke(pixels, 5)

    np.testing.assert_array_equal(got, np.rint(levels[..., 0]) / (255 * 25))


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e300])
def test_an_extreme_pixel_stays_within_its_windows(value):
    pixels = np.full((5, 40), 0.25)
    pixels[2, 3] = value

    got = MeanFilter.invoke(pixels, 3)

    np.testing.assert_array_equal(got[:, 5:], 0.25)
