"""Deprecated functions warn and still work, and the NumPy form each docstring gives agrees with
its function."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

from morpha import ByteImage, GlobalException, Point
from morpha._numerics import Point2D
from morpha.algorithms import conversion
from morpha.algorithms.statistical.PCA import PCA
from morpha.util.Distance import Distance
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.NonFlatSE import NonFlatSE
from morpha.util.Tools import Tools

RNG = np.random.default_rng(12)
P, Q = (v / v.sum() for v in RNG.random((2, 7)))
IMG, OTHER = ByteImage(5, 4), ByteImage(5, 4)
IMG.setByteArray(RNG.integers(0, 3, 20))
OTHER.setByteArray(RNG.integers(0, 3, 20))
MASK = IMG.newInstance(True)
LAB = conversion.XYZ2LAB.invoke(RNG.random((3, 4, 3)))


def lab_image():
    from morpha import from_numpy

    return from_numpy(LAB)


# function, its arguments, and the names its NumPy form uses
FORMS = [
    *[
        (getattr(Distance, name), (P, Q), {"p": P, "q": Q})
        for name in (
            "euclidean manhattan chebyshev innerProduct cosine intersection bhattacharyya "
            "chiSquare spectralAngleDistance"
        ).split()
    ],
    (Distance.EuclideanDistance, (1, 2, 4, 6), {"x1": 1, "y1": 2, "x2": 4, "y2": 6}),
    (Tools.hueDistance, (0.9, 0.2), {"h": 0.9, "ref": 0.2}),
    (Tools.mean, (P,), {"feature": P}),
    (Tools.sdev, (P,), {"feature": P}),
    (Tools.degree2radian, (30.0,), {"degree": 30.0}),
    (Tools.EuclideanNorm, (P,), {"v": P}),
    (Tools.dotProduct, (P, Q), {"a": P, "b": Q}),
    (Tools.VAddC, (P, 2.0), {"v": P, "c": 2.0}),
    (Tools.volume, (IMG, 0), {"img": IMG, "channel": 0}),
    (Tools.numberOfNonZeroPixels, (IMG,), {"img": IMG}),
    (Tools.numberOfDifferentPixels, (IMG, OTHER), {"img1": IMG, "img2": OTHER}),
    (PCA.getVariances, ([3.0, 1.0],), {"vals": [3.0, 1.0]}),
    (conversion.RGB2Gray.convert, (0.2, 0.4, 0.6), {"r": 0.2, "g": 0.4, "b": 0.6}),
    (conversion.RGB2AVG.convert, (20, 40, 90), {"r": 20, "g": 40, "b": 90}),
]


def quietly(function, *arguments):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return function(*arguments)


def numpy_form(function):
    return inspect.getdoc(function).split("NumPy: ``")[1].split("``")[0]


@pytest.mark.parametrize(
    "function, arguments, names", FORMS, ids=lambda v: getattr(v, "__name__", "")
)
def test_numpy_form(function, arguments, names):
    got = eval(numpy_form(function), {"np": np, **names})

    np.testing.assert_allclose(np.ravel(got), np.ravel(quietly(function, *arguments)))


def test_numpy_forms_of_points_and_images():
    points = [Point(1, 2), Point(4, 3), Point(2, 2)]
    centre = eval(numpy_form(Tools.centroid), {"np": np, "points": points})
    assert centre.tolist() == [Tools.centroid(points).x, Tools.centroid(points).y]
    mask = quietly(MASK.isFull, 0)
    assert eval(numpy_form(MASK.isFull), {"img": MASK, "c": 0}) == mask
    lab = lab_image()
    scaled = quietly(conversion.XYZ2LAB.scaleToByte, lab).getByteArray()
    got = eval(numpy_form(conversion.XYZ2LAB.scaleToByte), {"np": np, "lab": lab})
    assert got.ravel().tolist() == scaled.tolist()


@pytest.mark.parametrize(
    "call",
    [
        lambda: Distance.manhattan(P, Q),
        lambda: Tools.factorial(5),
        lambda: Tools.sdev([1.0, 2.0]),
        lambda: FlatSE.partialArcs(3),
        lambda: NonFlatSE.Gaussian(2).decompose(),
        lambda: GlobalException("x").getMessage(),
        lambda: Point(1, 2).getX(),
        lambda: Point2D(1.0, 2.0).getY(),
        lambda: conversion.HSY2RGB.convert(0.1, 0.5, 0.5),
    ],
)
def test_a_deprecated_function_warns_once_at_its_caller(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()

    assert [w.category for w in caught] == [DeprecationWarning]
    assert caught[0].filename == __file__


@pytest.mark.parametrize("n", [-1, 0, 1, 5, 12, 2.5, 3.0])
def test_factorial(n):
    expected = {-1: 0.0, 0: 1.0, 1: 1.0, 5: 120.0, 12: 479001600.0, 2.5: 0.0, 3.0: 6.0}

    assert quietly(Tools.factorial, n) == expected[n]
