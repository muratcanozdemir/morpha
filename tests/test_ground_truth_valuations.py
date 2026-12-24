"""Every valuation of the granulometries and covariances, recomputed with NumPy, SciPy and
scikit-image."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest
from _ground_truth import reference

from morpha.algorithms import texture
from morpha.util.se.FlatSE import FlatSE

ndi = reference("scipy.ndimage")
stats = reference("scipy.stats")
measure = reference("skimage.measure")
morphology = reference("skimage.morphology")


def module(name):
    return import_module(f"morpha.algorithms.texture.{name}")


def moments_hu(f, order):
    mu = measure.moments_central(f, order=3)
    return measure.moments_hu(measure.moments_normalized(mu, order=3))[order - 1]


def magnitude(f, shifted=False):
    spectrum = np.abs(np.fft.fft2(f, norm="ortho"))
    return np.fft.fftshift(spectrum) if shifted else spectrum


VALUATIONS = {
    "VOLUME": np.sum,
    "VARIANCE": np.var,
    "SKEWNESS": lambda f: stats.skew(f, axis=None),
    "KURTOSIS": lambda f: stats.kurtosis(f, axis=None, fisher=False),
    "MOMENT1": lambda f: moments_hu(f, 1),
    "MOMENT2": lambda f: moments_hu(f, 2),
    "FOURIER_VOLUME": lambda f: magnitude(f).sum(),
    "FOURIER_VARIANCE": lambda f: magnitude(f).var(),
    "FOURIER_KURTOSIS": lambda f: stats.kurtosis(magnitude(f), axis=None, fisher=False),
    "FOURIER_MOMENT1": lambda f: moments_hu(magnitude(f, shifted=True), 1),
}


def footprint(se):
    offsets = [(p.y, p.x) for p in se.getCoords()]
    reach = max(max(abs(y), abs(x)) for y, x in offsets)
    out = np.zeros((2 * reach + 1,) * 2, dtype=bool)
    for y, x in offsets:
        out[reach + y, reach + x] = True
    return out


def erode(f, fp):
    return ndi.grey_erosion(f, footprint=fp, mode="constant", cval=np.inf)


def dilate(f, fp):
    # SciPy reflects the footprint for a dilation, as the adjoint of its erosion needs.
    return ndi.grey_dilation(f, footprint=fp, mode="constant", cval=-np.inf)


def by_elements(element):
    def pair(f, i):
        fp = footprint(element(i))
        return dilate(erode(f, fp), fp), erode(dilate(f, fp), fp)

    return pair


def discs(f, i):
    steps = [
        ndi.generate_binary_structure(2, 1 + k % 2) for k in range((i - 1) * 2 + 1)
    ]  # radius 1, 3, ...: crosses and squares in turn

    def apply(g, first, second):
        for step in steps:
            g = first(g, step)
        for step in steps:
            g = second(g, step)
        return g

    return apply(f, erode, dilate), apply(f, dilate, erode)


def areas(f, i):
    return (
        morphology.area_opening(f, 3 * i, connectivity=2),
        morphology.area_closing(f, 3 * i, connectivity=2),
    )


def point_pair(i):
    se = FlatSE(2 * i + 1, 1, type(FlatSE.square(3).center)(i, 0))
    se.setXYBoolean(0, 0, True)
    se.setXYBoolean(2 * i, 0, True)
    return se


CASES = {
    "area": (
        module("AreaGranulometry"),
        lambda f, v: texture.AreaGranulometry.invoke(f, 2, 3, v),
        areas,
    ),
    "disc": (
        module("CircularGranulometry"),
        lambda f, v: texture.CircularGranulometry.invoke(f, 2, 2, v),
        discs,
    ),
    "horizontal": (
        module("HorizontalMorphologicalCovariance"),
        lambda f, v: texture.HorizontalMorphologicalCovariance.invoke(f, 2, v),
        by_elements(point_pair),
    ),
    "line": (
        module("LineGranulometry"),
        lambda f, v: texture.LineGranulometry.invoke(f, 2, v),
        by_elements(lambda i: FlatSE.hLine(2 * i + 1)),
    ),
    "circle": (
        module("RotationInvariantMorphologicalCovariance"),
        lambda f, v: texture.RotationInvariantMorphologicalCovariance.invoke(f, 2, 1, v),
        by_elements(FlatSE.circle),
    ),
    "spatial line": (
        module("SpatialLineGranulometry"),
        lambda f, v: texture.SpatialLineGranulometry.invoke(f, 2, v),
        by_elements(lambda i: FlatSE.hLine(2 * i + 1)),
    ),
}


@pytest.mark.parametrize("valuation", sorted([*VALUATIONS, "LOCATIONS"]))
@pytest.mark.parametrize("case", sorted(CASES))
def test_valuation(case, valuation):
    constants, invoke, filtered = CASES[case]
    if not hasattr(constants, valuation):
        pytest.skip("not a valuation of this operator")
    f = ndi.gaussian_filter(np.random.default_rng(5).random((19, 23)), 0.8)
    if case == "area":
        f = np.round(255 * f) / 255  # area filters read pixels as bytes

    def value(g):
        if valuation == "LOCATIONS":
            # The pixels that the filter changes, out of all of them.
            return (
                float(f.size) if g is f else float(np.sum(np.round(255 * g) != np.round(255 * f)))
            )
        return VALUATIONS[valuation](g)

    expected = [[value(g) / value(f) for g in filtered(f, i)] for i in (1, 2)]
    got = invoke(f, getattr(constants, valuation))

    np.testing.assert_allclose(got, np.transpose(expected).ravel(), rtol=1e-9, atol=1e-12)
