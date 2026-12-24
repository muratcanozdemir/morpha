"""The valuations of the granulometries and covariances, and weighted structuring elements."""

import importlib

import numpy as np
import pytest

from morpha import ByteImage, GlobalException, from_numpy
from morpha.algorithms.conversion.HSY2RGB import HSY2RGB
from morpha.algorithms.conversion.RGB2HSY import RGB2HSY
from morpha.algorithms.frequential.FFT import FFT
from morpha.algorithms.mm.gray.connected.GAreaClosing import GAreaClosing
from morpha.algorithms.mm.gray.connected.GAreaOpening import GAreaOpening
from morpha.algorithms.statistical.InvariantMoment import InvariantMoment
from morpha.algorithms.statistical.Kurtosis import Kurtosis
from morpha.algorithms.statistical.Skewness import Skewness
from morpha.algorithms.statistical.Variance import Variance
from morpha.util.se.NonFlatSE import NonFlatSE
from morpha.util.Tools import Tools

area = importlib.import_module("morpha.algorithms.texture.AreaGranulometry")
GRAY = from_numpy(np.random.default_rng(7).integers(1, 256, (12, 16), dtype=np.uint8))


def fourier(img, centred):
    return FFT.invoke(img, centred, 2)[0]


VALUATIONS = {
    "VOLUME": lambda img: Tools.volume(img, 0),
    "VARIANCE": Variance.invoke,
    "SKEWNESS": lambda img: Skewness().preprocess(img),
    "KURTOSIS": lambda img: Kurtosis().preprocess(img),
    "FOURIER_VOLUME": lambda img: Tools.volume(fourier(img, False), 0),
    "FOURIER_VARIANCE": lambda img: Variance.invoke(fourier(img, False)),
    "FOURIER_KURTOSIS": lambda img: Kurtosis().preprocess(fourier(img, False)),
    "MOMENT1": lambda img: InvariantMoment().preprocess(img, 1)[0],
    "MOMENT2": lambda img: InvariantMoment().preprocess(img, 2)[0],
    "FOURIER_MOMENT1": lambda img: InvariantMoment().preprocess(fourier(img, True), 1)[0],
}


@pytest.mark.parametrize("name", VALUATIONS)
def test_area_granulometry_divides_the_valuations(name):
    result = area.AreaGranulometry.invoke(GRAY, 2, 5, getattr(area, name))
    value = VALUATIONS[name]
    filtered = [f.invoke(GRAY, i * 5) for f in (GAreaOpening, GAreaClosing) for i in (1, 2)]
    np.testing.assert_allclose(result, [value(img) / value(GRAY) for img in filtered])


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("CircularGranulometry", (2, 1)),
        ("LineGranulometry", (2,)),
        ("SpatialLineGranulometry", (2,)),
        ("HorizontalMorphologicalCovariance", (2,)),
        ("RotationInvariantMorphologicalCovariance", (2, 1)),
    ],
)
def test_every_valuation_of_a_feature(name, arguments):
    module = importlib.import_module(f"morpha.algorithms.texture.{name}")
    invoke = getattr(module, name).invoke
    extra = (1, 1) if name == "SpatialLineGranulometry" else ()
    codes = {
        constant: value
        for constant, value in vars(module).items()
        if constant.isupper() and type(value) is int
    }
    results = {}
    for constant, code in codes.items():
        results[constant] = invoke(GRAY, *arguments, code, *extra)
        assert len(results[constant]) == len(results["VOLUME"]), constant
    assert len({tuple(np.round(r, 9)) for r in results.values()}) > 1
    with pytest.raises(GlobalException, match="valuation"):
        invoke(GRAY, *arguments, max(codes.values()) + 1, *extra)


def test_hsy_round_trip():
    rgb = np.random.default_rng(8).integers(0, 256, (6, 7, 3), dtype=np.uint8)
    hsy = RGB2HSY.invoke(rgb)
    back = HSY2RGB.invoke(hsy)
    assert np.abs(back.astype(int) - rgb).max() <= 1
    assert HSY2RGB.convert(*hsy[2, 3]) == back[2, 3].tolist()


@pytest.mark.parametrize("radius", [1, 2, 4])
def test_weighted_structuring_elements(radius):
    size = 2 * radius + 1
    gaussian = NonFlatSE.Gaussian(radius).to_numpy().reshape(size, size)
    assert gaussian.sum() == pytest.approx(1)
    np.testing.assert_allclose(gaussian, gaussian[::-1, ::-1])
    np.testing.assert_allclose(gaussian, gaussian.T)
    assert gaussian.argmax() == gaussian.size // 2

    horizontal, vertical = NonFlatSE.Gaussian(radius).decompose()
    product = vertical.to_numpy().reshape(size, 1) * horizontal.to_numpy().reshape(1, size)
    np.testing.assert_allclose(product, gaussian, atol=1e-12)

    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    cone = NonFlatSE.cone(radius, 1.0)
    assert cone.decompose() is None
    heights = cone.to_numpy().reshape(size, size)
    inside = np.hypot(x, y) <= radius
    assert heights[radius, radius] == 1 and np.isnan(heights[~inside]).all()
    np.testing.assert_allclose(
        heights[inside], 1 - np.hypot(x, y)[inside] / np.hypot(radius, radius)
    )


def test_reflection_of_a_weighted_element():
    kernel = np.arange(6.0).reshape(2, 3)
    se = NonFlatSE.box(ByteImage(3, 2))
    for x in range(3):
        for y in range(2):
            se.setXYDouble(x, y, kernel[y, x] / 5)
    reflected = se.reflection()
    np.testing.assert_allclose(reflected.to_numpy().reshape(2, 3), kernel[::-1, ::-1] / 5)
    assert (reflected.center.x, reflected.center.y) == (3 - 1 - se.center.x, 2 - 1 - se.center.y)
