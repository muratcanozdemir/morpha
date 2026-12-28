"""Attribute criteria pass exactly when their measure is at least the threshold."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morpha import ByteImage
from morpha._numerics import Point
from morpha.algorithms.mm.gray.connected.attribute.Diagonal import Diagonal
from morpha.algorithms.mm.gray.connected.attribute.Entropy import Entropy
from morpha.algorithms.mm.gray.connected.attribute.GeometricVolume import GeometricVolume
from morpha.algorithms.mm.gray.connected.attribute.HyperRectangleEdgeDifference import (
    HyperRectangleEdgeDifference,
)
from morpha.algorithms.mm.gray.connected.attribute.InvariantMoment import InvariantMoment
from morpha.algorithms.mm.gray.connected.attribute.Mean import Mean
from morpha.algorithms.mm.gray.connected.attribute.Sdev import Sdev
from morpha.algorithms.mm.gray.connected.attribute.SphereRadius import SphereRadius
from morpha.algorithms.mm.gray.connected.attribute.Volume import Volume
from morpha.algorithms.mm.gray.connected.GMaxTreeIncrMultiAttrOpening import (
    GMaxTreeIncrMultiAttrOpening,
)
from morpha.algorithms.mm.gray.connected.GMaxTreeNonIncrMultiAttrOpening import (
    GMaxTreeNonIncrMultiAttrOpening,
)
from morpha.algorithms.mm.multi.connected.attribute.MultiDiagonal import MultiDiagonal
from morpha.algorithms.mm.multi.connected.attribute.MultiGeometricVolume import (
    MultiGeometricVolume,
)
from morpha.algorithms.mm.multi.connected.attribute.MultiSdev import MultiSdev
from morpha.algorithms.mm.multi.connected.attribute.MultiSpectralVolume import (
    MultiSpectralVolume,
)


def _image(cdim: int = 1) -> ByteImage:
    img = ByteImage(5, 4, cdim)
    img.setByteArray(np.random.default_rng(4).integers(0, 256, 20 * cdim))
    return img


ZONES = [
    [(2, 1)],
    [(0, 0), (1, 1)],
    [(1, 0), (2, 0), (3, 0)],
    [(4, 3), (3, 2), (2, 3), (4, 0), (0, 1)],
]


def _measure(name: str, zone, levels: np.ndarray) -> float:
    """``levels`` holds the byte values ``[y][x][c]``."""
    values = np.array([levels[y, x] for x, y in zone], np.float64)
    xs, ys = zip(*zone)
    if name == "mean":
        return float(values.mean() / 255)
    if name == "sdev":
        return float(values.std())
    if name == "spread":
        return float(np.linalg.norm(values - values.mean(axis=0), axis=1).mean())
    if name == "volume":
        return float(values.sum())
    if name == "diagonal":
        return int(math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    if name == "entropy":
        p = np.unique(values, return_counts=True)[1] / len(values)
        return float(-(p * (np.log10(p) / math.log10(2.0))).sum())
    if name == "sphere":
        return float(np.linalg.norm(values - values.mean(axis=0), axis=1).max())
    edges = values.max(axis=0) - values.min(axis=0)
    if name == "geometric":
        return float(np.prod(edges))
    return float(edges.max() - edges.min())


@pytest.mark.parametrize(
    "name, criterion, cdim",
    [
        ("mean", Mean, 1),
        ("sdev", Sdev, 1),
        ("volume", Volume, 1),
        ("diagonal", Diagonal, 1),
        ("entropy", Entropy, 1),
        ("sphere", SphereRadius, 3),
        ("geometric", GeometricVolume, 3),
        ("edges", HyperRectangleEdgeDifference, 3),
        ("diagonal", MultiDiagonal, 3),
        ("geometric", MultiGeometricVolume, 3),
        ("volume", MultiSpectralVolume, 3),
        ("spread", MultiSdev, 3),
    ],
)
def test_the_threshold_is_the_least_passing_measure(name, criterion, cdim):
    img = _image(cdim)
    levels = img.getByteArray().reshape(4, 5, cdim)
    for zone in ZONES:
        points = [Point(x, y) for x, y in zone]
        value = _measure(name, zone, levels)
        margin = 1e-9 * max(1.0, abs(value))
        # Where the measure is computed by the same sums, equality itself passes.
        exact = name not in ("mean", "sdev", "entropy", "sphere", "spread")
        assert criterion(value if exact else value - margin).test(points, img)
        assert not criterion(value + margin).test(points, img)


@pytest.mark.parametrize("order", range(1, 9))
def test_invariant_moment_threshold(order):
    img = _image()
    points = [Point(x, y) for x, y in ZONES[-1]]
    criterion = InvariantMoment(0.0, order)
    value = criterion._invariantMoment(points, img, order)
    assert InvariantMoment(value, order).test(points, img)
    assert not InvariantMoment(value + max(abs(value), 1e-30) * 1e-9, order).test(points, img)


@pytest.mark.parametrize(
    "operator", [GMaxTreeIncrMultiAttrOpening, GMaxTreeNonIncrMultiAttrOpening]
)
def test_a_multi_attribute_opening_reads_the_colour_image(operator):
    img = _image(3)
    # Every zone passes a radius of 0, and only the root survives a radius out of reach.
    kept = operator.invoke(img, 1, SphereRadius(0))
    np.testing.assert_array_equal(kept.getByteArray(), img.getChannel(1).getByteArray())
    flat = operator.invoke(img, 1, SphereRadius(1000))
    assert set(flat.getByteArray()) == {img.getChannel(1).getByteArray().min()}
