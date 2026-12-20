"""Ratios that have theoretical bounds stay inside them, on images chosen to strain the borders."""

from __future__ import annotations

import numpy as np
import pytest
from _images import byte_image

from morpha.algorithms import texture
from morpha.algorithms.mm.gray import floating
from morpha.util.se.FloatingFlatSE import FloatingFlatSE

RNG = np.random.default_rng(41)


def images():
    for shape in [(3, 3), (5, 9), (9, 6), (11, 11)]:
        yield RNG.integers(0, 256, shape)
        dots = np.where(RNG.random(shape) < 0.2, 255, 0)
        dots[shape[0] // 2, shape[1] // 2] = 255
        yield dots
        # A bright middle row and column, dark corners.
        cross = np.zeros(shape, int)
        cross[shape[0] // 2] = cross[:, shape[1] // 2] = 255
        yield cross


IMAGES = list(images())


def within(values, low, high):
    values = np.asarray(values)
    assert (values >= low - 1e-12).all() and (values <= high + 1e-12).all(), values


@pytest.mark.parametrize("image", IMAGES)
def test_covariances_are_at_most_one(image):
    within(texture.MorphologicalCovariance.invoke(byte_image(image), 3), 0, 1)
    within(floating.FloatingCovariance.invoke(byte_image(image), 3, 1), 0, 1)


def test_covariance_counts_outside_as_background():
    # Only the middle pixel is set: no pair of distinct points can both be foreground.
    row = byte_image(np.array([[0, 255, 0]]))
    assert texture.MorphologicalCovariance.invoke(row, 1)[2] == 0.0


@pytest.mark.parametrize("image", IMAGES)
@pytest.mark.parametrize(
    "name, arguments",
    [
        ("HorizontalMorphologicalCovariance", (3, 0)),
        ("RotationInvariantMorphologicalCovariance", (3, 1, 0)),
    ],
)
def test_openings_lose_volume_and_closings_gain_it(name, arguments, image):
    values = getattr(texture, name).invoke(byte_image(image), *arguments)
    within(values[:3], 0, 1)
    within(values[3:], 1, np.inf)


@pytest.mark.parametrize("image", IMAGES)
@pytest.mark.parametrize(
    "name", ["GFloatingErosion", "GFloatingDilation", "GFloatingOpening", "GFloatingClosing"]
)
def test_floating_operators_stay_within_the_input_range(name, image):
    se = FloatingFlatSE.circle(2, 16)
    out = getattr(floating, name).invoke(byte_image(image), se).getByteArray()
    within(out, image.min(), image.max())
