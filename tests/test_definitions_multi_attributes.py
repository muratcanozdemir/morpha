"""Vector attributes of flat zones, against NumPy."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _images import double_image

from morpha import Point
from morpha.algorithms.mm.gray.connected.attribute.InvariantMoment import InvariantMoment
from morpha.algorithms.mm.gray.connected.attribute.MultiInvariantMoment import (
    MultiInvariantMoment,
)
from morpha.algorithms.mm.multi.connected.attribute.MultiSdev import MultiSdev
from morpha.algorithms.mm.multi.connected.attribute.MultiSdev2 import MultiSdev2

F = np.random.default_rng(5).random((5, 6, 3))
ZONE = [Point(x, y) for x, y in [(0, 0), (1, 0), (2, 1), (2, 2), (3, 2), (5, 4)]]
VECTORS = np.array([F[p.y, p.x] for p in ZONE])


def passes_exactly_up_to(make, value: float) -> None:
    """``make(threshold)`` keeps the zone for thresholds below ``value`` and not above."""
    image = double_image(F)
    margin = 1e-9 * max(abs(value), 1e-12)
    assert make(value - margin).test(ZONE, image)
    assert not make(value + margin).test(ZONE, image)


def test_multi_sdev_is_the_mean_distance_to_the_mean():
    distance = np.linalg.norm(VECTORS - VECTORS.mean(0), axis=1).mean()
    passes_exactly_up_to(MultiSdev, 255.0 * distance)


def test_multi_sdev2_is_the_deviation_of_the_channel_means():
    passes_exactly_up_to(MultiSdev2, 255.0 * VECTORS.mean(0).std())


@pytest.mark.parametrize("order", range(1, 9))
def test_vector_invariant_moment_is_the_gray_one_of_the_norm(order):
    norm = double_image(np.linalg.norm(F, axis=2))
    value = InvariantMoment(0.0, order)._invariantMoment(ZONE, norm, order)
    assert math.isfinite(value) and value != 0.0
    vector = MultiInvariantMoment(value, order)._invariantMoment(ZONE, double_image(F), order)
    assert vector == pytest.approx(value, rel=1e-9)
    passes_exactly_up_to(lambda t: MultiInvariantMoment(t, order), vector)
