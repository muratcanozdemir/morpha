"""The arguments that may be left out, and what leaving them out means."""

from __future__ import annotations

import numpy as np
import pytest

from morpha.algorithms.frequential import DFT2D
from morpha.algorithms.histogram import (
    HSY733Histogram,
    HSY744Histogram,
    HSY833Histogram,
    Histogram,
    RGB27Histogram,
    RGB64Histogram,
)
from morpha.algorithms.linear import Laplacian, Prewitt, Sobel
from morpha.algorithms.mm.gray.geo import FastGrayReconstruction

RNG = np.random.default_rng(3)
GRAY = RNG.integers(0, 256, (6, 7)).astype(np.uint8)
COLOR = RNG.integers(0, 256, (6, 7, 3)).astype(np.uint8)
QUANTISED = np.zeros((6, 7, 3), np.uint8)


@pytest.mark.parametrize(
    "algorithm, images, defaults",
    [
        (Sobel, [GRAY], [Sobel.GRAD, False]),
        (Prewitt, [GRAY], [Prewitt.GRAD]),
        (Laplacian, [GRAY], [False]),
        (DFT2D, [GRAY], [False]),
        (Histogram, [GRAY], [False]),
        (HSY733Histogram, [QUANTISED], [False]),
        (HSY744Histogram, [QUANTISED], [False]),
        (HSY833Histogram, [QUANTISED], [False]),
        (RGB27Histogram, [COLOR], [False]),
        (RGB64Histogram, [COLOR], [False]),
        (FastGrayReconstruction, [GRAY // 2, GRAY], [8, False]),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_default_arguments(algorithm, images, defaults):
    np.testing.assert_equal(algorithm.invoke(*images), algorithm.invoke(*images, *defaults))
