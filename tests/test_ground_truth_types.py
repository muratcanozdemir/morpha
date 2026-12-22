"""Every image type against NumPy, SciPy and scikit-image: values that do not fit a byte, outputs
that keep their input's type, and the utilities behind the operators."""

from __future__ import annotations

from functools import cmp_to_key

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image

from morpha import DoubleImage, GlobalException, Point
from morpha.algorithms.conversion.EuclideanDistanceFromLABColor import (
    EuclideanDistanceFromLABColor,
)
from morpha.algorithms.flatzones.color.ColorFZRGB import ColorFZRGB
from morpha.algorithms.flatzones.gray.GrayFZ import GrayFZ
from morpha.algorithms.mm.gray.connected import (
    GAreaClosing,
    GAreaOpening,
    GMaxTreeIncrAttrClosing,
    GMaxTreeIncrAttrOpening,
    GMaxTreeNonIncrAttrOpening,
)
from morpha.algorithms.mm.gray.connected import attribute as attributes
from morpha.algorithms.mm.multi.geo.MFastReconstruction import MFastReconstruction
from morpha.algorithms.mm.multi.MLambdaLeveling import MLambdaLeveling
from morpha.algorithms.mm.multi.MMaxGradient import MMaxGradient
from morpha.algorithms.segmentation.OtsuThreshold import OtsuThreshold
from morpha.util import Distance
from morpha.util.ordering.BitMix import BitMix
from morpha.util.ordering.CustomLexico import CustomLexico
from morpha.util.ordering.EuclideanNorm import EuclideanNorm
from morpha.util.ordering.Lexico import Lexico
from morpha.util.ordering.LexicoCIELAB import LexicoCIELAB
from morpha.util.ordering.ReverseLexico import ReverseLexico
from morpha.util.ordering.SpectralAngular import SpectralAngular
from morpha.util.se.FlatSE import FlatSE

RNG = np.random.default_rng(29)

# Distinct values that share a byte: 16-bit counts, and doubles closer than 1/255.
FINE = {
    "integer": np.array([1000, 2000, 3000], np.int32),
    "double": np.array([0.5, 0.5001, 0.5002]),
}


@pytest.mark.parametrize("kind", FINE)
def test_flat_zones_keep_values_that_share_a_byte_apart(kind):
    measure = reference("skimage.measure")
    f = RNG.choice(FINE[kind], (12, 15))
    want = measure.label(np.unique(f, return_inverse=True)[1].reshape(f.shape) + 1, connectivity=2)
    got = np.asarray(GrayFZ.invoke(f.copy()))
    assert len(np.unique(got)) == want.max()
    assert len(np.unique(np.stack([got.ravel(), want.ravel()]), axis=1).T) == want.max()

    colour = np.stack([f, f, f], axis=-1)
    colour[..., 1] = f[::-1]
    _, codes = np.unique(colour.reshape(-1, 3), axis=0, return_inverse=True)
    want = measure.label(codes.reshape(f.shape) + 1, connectivity=2)
    got = np.asarray(ColorFZRGB.invoke(colour))
    assert len(np.unique(got)) == want.max()
    assert len(np.unique(np.stack([got.ravel(), want.ravel()]), axis=1).T) == want.max()


@pytest.mark.parametrize("rgb", [(1.0, 0.0, 0.0), (0.2, 0.4, 0.8), (100 / 255, 150 / 255, 0.0)])
def test_a_colour_is_at_no_lab_distance_from_itself(rgb):
    skcolor = reference("skimage.color")
    pixel = np.array([[rgb]])
    got = np.asarray(EuclideanDistanceFromLABColor.invoke(double_image(pixel), *rgb))
    assert got.item() == pytest.approx(0, abs=1e-9)

    other = np.array([[[77, 153, 26]]]) / 255
    lab = [skcolor.rgb2lab(c)[0, 0] * [2.55, 1, 1] for c in (pixel, other)]
    got = np.asarray(EuclideanDistanceFromLABColor.invoke(double_image(other), *rgb))
    want = np.linalg.norm(lab[0] - lab[1]) / 255 / np.sqrt(3)
    assert got.item() == pytest.approx(want, abs=1e-4)


@pytest.mark.parametrize("levels", [3, 4, 16, 256, 1000])
def test_otsu_threshold_separates_the_levels_otsu_counted(levels):
    filters = reference("skimage.filters")
    f = RNG.choice([0.0, 0.1, 120 / 255, 0.9], (9, 11))
    counted = np.floor((levels - 1) * f + 0.5).astype(np.int64)
    values, counts = np.unique(counted, return_counts=True)
    want = counted > filters.threshold_otsu(hist=(counts, values))
    got = np.asarray(OtsuThreshold.invoke(double_image(f), levels))
    assert np.array_equal(got.astype(bool), want)


@pytest.mark.parametrize("area", [1, 4, 25])
def test_area_filters_of_a_double_image_are_scikit_images_on_the_grey_levels(area):
    morphology = reference("skimage.morphology")
    f = RNG.random((17, 13))
    levels = np.floor(255 * f + 0.5).astype(np.uint8)
    pairs = [
        (GAreaOpening, morphology.area_opening),
        (GAreaClosing, morphology.area_closing),
    ]
    for ours, theirs in pairs:
        got = ours.invoke(double_image(f), area)
        assert isinstance(got, DoubleImage)
        want = theirs(levels, area, connectivity=2)
        np.testing.assert_allclose(got.to_numpy(), want / 255, atol=1e-12)

    for operator in (GMaxTreeIncrAttrOpening, GMaxTreeIncrAttrClosing, GMaxTreeNonIncrAttrOpening):
        closing = operator is GMaxTreeIncrAttrClosing
        theirs = morphology.area_closing if closing else morphology.area_opening
        got = operator.invoke(double_image(f), attributes.Area(area))
        assert isinstance(got, DoubleImage)
        want = theirs(levels, area, connectivity=2)
        np.testing.assert_allclose(got.to_numpy(), want / 255, atol=1e-12)


def test_area_opening_rejects_doubles_outside_the_unit_interval():
    with pytest.raises(GlobalException):
        GAreaOpening.invoke(double_image(np.array([[0.0, 2.0]])), 1)


def test_the_multivariate_gradient_of_doubles_is_the_largest_range_of_any_channel():
    ndimage = reference("scipy.ndimage")
    f = RNG.random((10, 12, 3))  # not on the byte grid
    spread = [
        ndimage.grey_dilation(f[..., c], size=3, mode="nearest")
        - ndimage.grey_erosion(f[..., c], size=3, mode="nearest")
        for c in range(3)
    ]
    got = MMaxGradient.invoke(double_image(f), FlatSE.square(3))
    assert isinstance(got, DoubleImage)
    np.testing.assert_allclose(got.to_numpy(), np.max(spread, axis=0))


def test_reconstruction_under_a_double_mask_keeps_its_values():
    morphology = reference("skimage.morphology")
    mask = RNG.random((14, 11))
    mask[5, 4] = 0.9  # the seed lies under the mask, where a leveling is this reconstruction
    marker = np.zeros_like(mask, dtype=np.uint8)
    marker[5, 4] = 200
    got = MFastReconstruction.invoke(byte_image(marker), double_image(mask), 8, False, Lexico())
    assert isinstance(got, DoubleImage)
    want = morphology.reconstruction(marker / 255, mask)
    np.testing.assert_allclose(got.to_numpy(), want)

    got = MLambdaLeveling.invoke(
        double_image(mask), byte_image(marker), FlatSE.square(3), Lexico(), 0
    )
    assert isinstance(got, DoubleImage)
    np.testing.assert_allclose(got.to_numpy(), want)


def test_entropy_of_grey_pixels_stored_as_colour_is_scipys():
    stats = reference("scipy.stats")
    values = np.arange(256, dtype=np.uint8)
    colour = byte_image(np.stack([values, values, values], axis=-1)[None])
    points = [Point(x, 0) for x in range(256)]
    want = stats.entropy(np.ones(256), base=2)  # 256 levels, one pixel each
    assert attributes.MultiEntropy(want - 1e-9).test(points, colour)
    assert not attributes.MultiEntropy(want + 1e-9).test(points, colour)


@pytest.mark.parametrize(
    "attribute",
    [
        attributes.Mean(0),
        attributes.Volume(0),
        attributes.Sdev(0),
        attributes.Entropy(0),
        attributes.InvariantMoment(0, 1),
    ],
    ids=lambda a: type(a).__name__,
)
def test_grey_attributes_reject_colour_images(attribute):
    with pytest.raises(GlobalException):
        attribute.test([Point(0, 0)], byte_image(np.ones((2, 2, 3), np.uint8)))


def test_distances_are_scipys():
    spatial = reference("scipy.spatial.distance")
    p, q = RNG.random((2, 9))
    assert Distance.euclidean(p, q) == pytest.approx(spatial.euclidean(p, q))
    assert Distance.manhattan(p, q) == pytest.approx(spatial.cityblock(p, q))
    assert Distance.chebyshev(p, q) == pytest.approx(spatial.chebyshev(p, q))
    assert Distance.cosine(p, q) == pytest.approx(1 - spatial.cosine(p, q))  # a similarity
    assert Distance.spectralAngleDistance(p, q) == pytest.approx(
        np.arccos(1 - spatial.cosine(p, q))
    )
    assert Distance.innerProduct(p, q) == pytest.approx(np.dot(p, q))
    p, q = p / p.sum(), q / q.sum()
    assert Distance.intersection(p, q) == pytest.approx(1 - np.minimum(p, q).sum())
    assert Distance.bhattacharyya(p, q) == pytest.approx(np.sqrt(1 - np.sqrt(p * q).sum()))
    assert Distance.chiSquare(p, q) == pytest.approx(np.sum((p - q) ** 2 / (p + q)))


def morton(v):
    """The three bytes interleaved, most significant bits first."""
    bits = np.unpackbits(np.floor(255 * v + 0.5).astype(np.uint8)[:, None], axis=1)
    return int("".join(map(str, bits.T.ravel())), 2)


# Each ordering as a NumPy sort key, most significant part first.
ORDERINGS = [
    (Lexico(), lambda v: (v[0], v[1], v[2])),
    (ReverseLexico(), lambda v: (v[2], v[1], v[0])),
    (CustomLexico([1, 2, 0]), lambda v: (v[1], v[2], v[0])),
    (EuclideanNorm(), lambda v: (np.linalg.norm(v), *v)),
    (BitMix(), lambda v: (morton(v),)),
    (
        SpectralAngular(),
        lambda v: (np.arccos(min(v.sum() / np.sqrt(3) / np.linalg.norm(v), 1)), *v),
    ),
    (LexicoCIELAB(), lambda v: (v[0], v[1] ** 2 + v[2] ** 2, v[1], v[2])),
]


@pytest.mark.parametrize("ordering, key", ORDERINGS, ids=lambda o: type(o).__name__)
def test_orderings_sort_as_numpy_does(ordering, key):
    vectors = RNG.integers(1, 5, (60, 3)) / 4
    keys = np.array([key(v) for v in vectors], dtype=np.float64)
    want = vectors[np.lexsort(keys.T[::-1])]
    got = sorted(vectors, key=cmp_to_key(ordering.compare))
    assert np.array_equal(got, want)
