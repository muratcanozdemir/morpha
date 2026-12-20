"""Region attributes and vector orderings against their definitions."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _images import byte_image

from morpha import Point
from morpha.algorithms.mm.gray.connected import attribute as gray
from morpha.algorithms.mm.multi.connected import attribute as multi
from morpha.algorithms.statistical import InvariantMoment
from morpha.util import Tools
from morpha.util.ordering.BitMix import BitMix
from morpha.util.ordering.CompositeOrdering import CompositeOrdering
from morpha.util.ordering.CustomLexico import CustomLexico
from morpha.util.ordering.Lexico import Lexico
from morpha.util.ordering.LexicoCIELAB import LexicoCIELAB
from morpha.util.ordering.ReverseLexico import ReverseLexico
from morpha.util.ordering.SpectralAngular import SpectralAngular

RNG = np.random.default_rng(31)
A = RNG.integers(0, 256, (6, 7))
C = RNG.integers(0, 256, (6, 7, 3))
MASK = RNG.random((6, 7)) < 0.5
PIXELS = [Point(int(x), int(y)) for y, x in zip(*np.nonzero(MASK))]
V = A[MASK]
W = C[MASK]
YS, XS = np.nonzero(MASK)


def entropy(values):
    p = np.unique(values, return_counts=True)[1] / len(values)
    return -(p * np.log2(p)).sum()


def check(attribute_class, value, image, *extra):
    """The region passes exactly when ``value`` reaches the threshold."""
    margin = max(abs(value) * 1e-9, 1e-12)
    assert attribute_class(value - margin, *extra).test(PIXELS, image)
    assert not attribute_class(value + margin, *extra).test(PIXELS, image)


RANGES = W.max(axis=0) - W.min(axis=0)
MEANS = (W / 255.0).mean(axis=0)


@pytest.mark.parametrize(
    "name, value",
    [
        ("Area", len(V)),
        ("Mean", V.mean() / 255),
        ("Sdev", V.std()),
        ("Entropy", entropy(V)),
    ],
)
def test_gray_attributes(name, value):
    check(
        getattr(gray, name, None)
        or __import__(
            f"morpha.algorithms.mm.gray.connected.attribute.{name}", fromlist=[name]
        ).__dict__[name],
        value,
        byte_image(A),
    )


@pytest.mark.parametrize(
    "name, value",
    [
        ("GeometricVolume", np.prod(RANGES)),
        ("HyperRectangleEdgeDifference", RANGES.max() - RANGES.min()),
        ("SphereRadius", np.linalg.norm(W - W.mean(axis=0), axis=1).max()),
        (
            "MultiEntropy",
            entropy((np.linalg.norm(W / 255, axis=1) / math.sqrt(3) * 255).astype(int)),
        ),
        ("MultiSdev", np.linalg.norm(W / 255 - MEANS, axis=1).mean() * 255),
    ],
)
def test_colour_attributes(name, value):
    module = __import__(f"morpha.algorithms.mm.gray.connected.attribute.{name}", fromlist=[name])
    check(getattr(module, name), float(value), byte_image(C))


@pytest.mark.parametrize(
    "name, value",
    [
        ("MultiDiagonal", int(math.hypot(np.ptp(XS), np.ptp(YS)))),
        ("MultiGeometricVolume", np.prod(RANGES)),
        ("MultiSpectralVolume", W.sum()),
        ("MultiSdev2", MEANS.std() * 255),
    ],
)
def test_vector_attributes(name, value):
    module = __import__(f"morpha.algorithms.mm.multi.connected.attribute.{name}", fromlist=[name])
    check(getattr(module, name), float(value), byte_image(C))
    assert multi


@pytest.mark.parametrize("order", range(1, 9))
def test_invariant_moment_attribute_is_the_moment_of_the_region(order):
    image = byte_image(A)
    region = byte_image(np.where(MASK, A, 0))
    value = InvariantMoment.invoke(region, order)[0]
    module = __import__(
        "morpha.algorithms.mm.gray.connected.attribute.InvariantMoment", fromlist=["x"]
    )
    check(module.InvariantMoment, value, image, order)


def morton(v):
    levels = [int(round(c * 255)) for c in v]
    return [(level >> bit) & 1 for bit in range(7, -1, -1) for level in levels]


def angle(v):
    return math.acos(min(1.0, sum(v) / math.sqrt(3) / np.linalg.norm(v)))


@pytest.mark.parametrize(
    "ordering, key",
    [
        (BitMix(), morton),
        (CustomLexico(3), list),
        (CustomLexico([2, 0, 1]), lambda v: [v[2], v[0], v[1]]),
        (LexicoCIELAB(), lambda v: [v[0], v[1] ** 2 + v[2] ** 2, v[1], v[2]]),
        (SpectralAngular(), lambda v: [angle(v), *v]),
    ],
)
def test_orderings(ordering, key):
    values = (RNG.integers(1, 256, (12, 3)) / 255).tolist()
    ranked = sorted(values, key=key)
    assert ordering.min(values) == ranked[0]
    assert ordering.max(values) == ranked[-1]
    assert ordering.rank(list(values), 5) == ranked[5]


def test_composite_ordering_takes_the_majority():
    majority = CompositeOrdering([Lexico(), ReverseLexico(), CustomLexico([1, 0, 2])])
    assert majority.compare([0.1, 0.9, 0.9], [0.9, 0.1, 0.1]) == 1
    assert majority.compare([0.9, 0.1, 0.1], [0.1, 0.9, 0.9]) == -1
    assert majority.compare([0.5] * 3, [0.5] * 3) == 0
    assert Tools.cmpr(1.0, 2.0) < 0
