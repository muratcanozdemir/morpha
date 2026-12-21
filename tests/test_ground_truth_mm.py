"""Morphology built from dilations, erosions and reconstructions, compared with SciPy and
scikit-image. Vector operators are compared through the ranks of a lexicographic order."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import bools, byte_image, double_image, doubles, mask_image, pixels

from morpha.algorithms.mm import binary, gray, multi
from morpha.algorithms.mm.binary import geo as bgeo
from morpha.algorithms.mm.gray import geo as ggeo
from morpha.algorithms.mm.gray import nonflat
from morpha.algorithms.mm.multi import geo as mgeo
from morpha.algorithms.texture.SmoothnessFactor import SmoothnessFactor
from morpha import Point
from morpha.util.ordering import Lexico
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.NonFlatSE import NonFlatSE

ndi = reference("scipy.ndimage")
morphology = reference("skimage.morphology")
color = reference("skimage.color")

RNG = np.random.default_rng(53)
SQUARE = np.ones((3, 3), dtype=bool)
CROSS = ndi.generate_binary_structure(2, 1)


def smooth(shape=(18, 21), seed=None) -> np.ndarray:
    generator = RNG if seed is None else np.random.default_rng(seed)
    f = ndi.gaussian_filter(generator.random(shape), 1.2)
    return (np.round((f - f.min()) / np.ptp(f) * 12) * 20).astype(np.uint8)


def dilate(f, fp):
    return ndi.grey_dilation(f, footprint=fp, mode="constant", cval=0)


def erode(f, fp):
    return ndi.grey_erosion(f, footprint=fp, mode="constant", cval=f.max())


def by_dilation(marker, mask, fp=SQUARE):
    return morphology.reconstruction(np.minimum(marker, mask), mask, "dilation", fp).astype(int)


def by_erosion(marker, mask, fp=SQUARE):
    return morphology.reconstruction(np.maximum(marker, mask), mask, "erosion", fp).astype(int)


def test_binary_gradients_and_top_hats():
    f = RNG.random((17, 19)) < 0.55
    image, se = mask_image(f), FlatSE.square(3)
    grown = ndi.binary_dilation(f, SQUARE)
    shrunk = ndi.binary_erosion(f, SQUARE, border_value=1)
    opened = ndi.binary_dilation(shrunk, SQUARE)
    closed = ndi.binary_erosion(grown, SQUARE, border_value=1)
    for got, want in [
        (binary.BGradient.invoke(image, se), grown ^ shrunk),
        (binary.BExternGradient.invoke(image, se), grown ^ f),
        (binary.BInternGradient.invoke(image, se, True), f ^ shrunk),
        (binary.BTopHat.invoke(image, se), f ^ opened),
        (binary.BBotHat.invoke(image, se), closed ^ f),
    ]:
        assert np.array_equal(bools(got), want)


@pytest.mark.parametrize(
    "kind,metric",
    [
        (binary.FeatureTransform.CHESSBOARD, "chessboard"),
        (binary.FeatureTransform.CITYBLOCK, "taxicab"),
    ],
)
def test_feature_transform_is_the_distance_to_the_foreground(kind, metric):
    f = RNG.random((17, 19)) < 0.05
    got = pixels(binary.FeatureTransform.invoke(mask_image(f), kind))
    assert np.array_equal(got, ndi.distance_transform_cdt(~f, metric=metric))


@pytest.mark.parametrize("se,fp", [(FlatSE.square(3), SQUARE), (FlatSE.cross(3), CROSS)])
def test_binary_geodesy(se, fp):
    mask = RNG.random((17, 19)) < 0.6
    marker = RNG.random((17, 19)) < 0.1
    a, m = mask_image(marker), mask_image(mask)
    step = ndi.binary_dilation(marker, fp) & mask
    assert np.array_equal(bools(bgeo.BGeodesicDilation.invoke(a, se, m)), step)
    step = ndi.binary_erosion(marker, fp, border_value=1) | mask
    assert np.array_equal(bools(bgeo.BGeodesicErosion.invoke(a, se, m)), step)
    want = ndi.binary_propagation(marker & mask, fp, mask=mask)
    assert np.array_equal(bools(bgeo.BReconstructionByDilation.invoke(a, se, m)), want)
    dual = ~ndi.binary_propagation(~(marker | mask), fp, mask=~mask)
    assert np.array_equal(bools(bgeo.BReconstructionByErosion.invoke(a, se, m)), dual)


def test_binary_opening_and_closing_by_reconstruction():
    f = RNG.random((21, 23)) < 0.65
    se, fp = FlatSE.square(3), SQUARE
    seeds = ndi.binary_erosion(f, fp, border_value=1)
    want = ndi.binary_propagation(seeds, SQUARE, mask=f)
    assert np.array_equal(bools(bgeo.BOpeningByReconstruction.invoke(mask_image(f), se)), want)
    grown = ndi.binary_dilation(f, fp)
    want = ~ndi.binary_propagation(~grown, SQUARE, mask=~f)
    assert np.array_equal(bools(bgeo.BClosingByReconstruction.invoke(mask_image(f), se)), want)


def test_grey_residues_and_geodesy():
    f, g = smooth(), smooth()
    image, other, se = byte_image(f), byte_image(g), FlatSE.square(3)
    d, e = dilate(f, SQUARE).astype(int), erode(f, SQUARE).astype(int)
    opened = by_dilation(e, f)
    closed = by_erosion(d, f)
    top = f - dilate(erode(f, SQUARE), SQUARE).astype(int)
    bottom = erode(dilate(f, SQUARE), SQUARE).astype(int) - f
    for got, want in [
        (gray.GExternGradient.invoke(image, se), d - f),
        (gray.GInternGradient.invoke(image, se), f - e),
        (gray.GLaplacian.invoke(image, se), np.abs(d + e - 2 * f.astype(int))),
        (ggeo.GGeodesicDilation.invoke(image, se, other), np.minimum(d, g)),
        (ggeo.GGeodesicErosion.invoke(image, se, other), np.maximum(e, g)),
        (ggeo.GOpeningByReconstruction.invoke(image, se), opened),
        (ggeo.GClosingByReconstruction.invoke(image, se), closed),
        (ggeo.GTopHatByReconstruction.invoke(image, se), f - opened),
        (ggeo.GBotHatByReconstruction.invoke(image, se), closed - f),
    ]:
        assert np.array_equal(pixels(got), want)
    # Addition and subtraction saturate one after the other.
    want = np.clip(np.clip(f.astype(int) + top, 0, 255) - bottom, 0, 255)
    assert np.array_equal(pixels(gray.GContrastEnhancement.invoke(image, se)), want)


def test_occo_is_the_mean_of_open_close_and_close_open():
    f = smooth() / 255
    opening = lambda g: dilate(erode(g, SQUARE), SQUARE)  # noqa: E731
    closing = lambda g: erode(dilate(g, SQUARE), SQUARE)  # noqa: E731
    got = doubles(gray.GOCCO.invoke(double_image(f), FlatSE.square(3)))
    np.testing.assert_allclose(got, (closing(opening(f)) + opening(closing(f))) / 2)


def test_differential_morphological_profile():
    f = smooth()
    frames = gray.GDMP.invoke(byte_image(f), 3)
    for offset, first, rebuild in [(3, erode, by_dilation), (0, dilate, by_erosion)]:
        marker, previous = f, f.astype(int)
        for i in range(3):
            marker = first(marker, CROSS)
            current = rebuild(marker, f)
            assert np.array_equal(pixels(frames[offset + i]), np.abs(current - previous))
            previous = current


def test_median_of_two_images_and_interpolation():
    f, g = smooth(), smooth()
    lower, upper = np.minimum(f, g), np.maximum(f, g)
    median, z, w = lower, lower, upper
    while True:
        z, w = dilate(z, SQUARE), ndi.grey_erosion(w, footprint=SQUARE, mode="constant", cval=255)
        step = np.maximum(np.minimum(z, w), median)
        if np.array_equal(step, median):
            break
        median = step
    got = gray.GMedianImage.invoke(byte_image(f), byte_image(g))
    assert np.array_equal(pixels(got), median)
    frames = gray.GInterpolation.invoke(byte_image(f), byte_image(g), 1)
    assert len(frames) == 5
    assert np.array_equal(pixels(frames[2]), median)


@pytest.mark.parametrize("size", [3, 5])
def test_smoothness_is_the_volume_kept_by_a_median_filter(size):
    f = smooth()
    want = ndi.median_filter(f, size, mode="nearest").sum() / f.sum()
    assert SmoothnessFactor.invoke(byte_image(f), size) == pytest.approx(want)


def test_nonflat_opening_and_closing():
    f, weights = RNG.random((14, 15)), RNG.random((3, 5)) / 4
    image, se = double_image(f), NonFlatSE(Point(2, 1), weights.tolist())

    def d(g):
        return ndi.grey_dilation(g, structure=weights, mode="constant", cval=-np.inf)

    def e(g):
        return ndi.grey_erosion(g, structure=weights, mode="constant", cval=np.inf)

    np.testing.assert_allclose(doubles(nonflat.GNFOpening.invoke(image, se)), d(e(f)))
    np.testing.assert_allclose(doubles(nonflat.GNFClosing.invoke(image, se)), e(d(f)))


# -- vector morphology --------------------------------------------------------


class Ranks:
    """Colour images with few colours, and their ranks in lexicographic order."""

    def __init__(self, *greys):
        palette = np.array([[0, 0, 0], [0, 9, 0], [3, 0, 7], [3, 1, 0], [200, 0, 0]])
        self.palette = palette.astype(np.uint8)
        self.ranks = [np.minimum(g // 50, 4).astype(np.uint8) for g in greys]
        self.images = [byte_image(self.palette[r]) for r in self.ranks]

    def check(self, got, want):
        assert np.array_equal(pixels(got), self.palette[want])


@pytest.mark.parametrize("se,fp", [(FlatSE.square(3), SQUARE), (FlatSE.cross(3), CROSS)])
def test_vector_morphology(se, fp):
    v = Ranks(smooth())
    (r,), (image,), order = v.ranks, v.images, Lexico()
    v.check(multi.MDilation.invoke(image, se, order), dilate(r, fp))
    v.check(multi.MErosion.invoke(image, se, order), erode(r, fp))
    v.check(multi.MOpening.invoke(image, se, order), dilate(erode(r, fp), fp))
    v.check(multi.MClosing.invoke(image, se, order), erode(dilate(r, fp), fp))
    for rank in (0, len(se.getCoords()) // 2, len(se.getCoords()) - 1):
        want = ndi.rank_filter(r, rank, footprint=fp, mode="nearest")
        v.check(multi.MRankFilter.invoke(image, se, order, rank), want)


def test_vector_geodesy_and_reconstruction():
    v = Ranks(smooth(), smooth())
    (a, b), (marker, mask), order, se = v.ranks, v.images, Lexico(), FlatSE.square(3)
    v.check(
        mgeo.MGeodesicDilation.invoke(marker, se, mask, order), np.minimum(dilate(a, SQUARE), b)
    )
    v.check(mgeo.MGeodesicErosion.invoke(marker, se, mask, order), np.maximum(erode(a, SQUARE), b))
    v.check(mgeo.MReconstructionByDilation.invoke(marker, se, mask, order), by_dilation(a, b))
    v.check(mgeo.MReconstructionByErosion.invoke(marker, se, mask, order), by_erosion(a, b))
    v.check(mgeo.MFastReconstruction.invoke(marker, mask, 8, False, order), by_dilation(a, b))
    v.check(mgeo.MFastReconstruction.invoke(marker, mask, 8, True, order), by_erosion(a, b))


@pytest.mark.parametrize(
    "op,first,rebuild",
    [
        (mgeo.MOpeningByReconstruction, erode, by_dilation),
        (mgeo.MOpeningByReconstructionClassic, erode, by_dilation),
        (mgeo.MClosingByReconstruction, dilate, by_erosion),
        (mgeo.MClosingByReconstructionClassic, dilate, by_erosion),
    ],
)
def test_vector_opening_and_closing_by_reconstruction(op, first, rebuild):
    v = Ranks(smooth())
    (r,), (image,) = v.ranks, v.images
    v.check(op.invoke(image, FlatSE.square(3), Lexico()), rebuild(first(r, SQUARE), r))


def test_per_channel_gradients():
    f = np.stack([smooth(), smooth(), smooth()], axis=-1)
    inner = np.stack([f[..., c] - erode(f[..., c], SQUARE).astype(int) for c in range(3)], -1)
    full = np.stack(
        [dilate(f[..., c], SQUARE).astype(int) - erode(f[..., c], SQUARE) for c in range(3)], -1
    )
    image, se = byte_image(f), FlatSE.square(3)
    got = doubles(multi.MEuclideanGradient.invoke(image, se))
    np.testing.assert_allclose(got, np.linalg.norm(inner / 255, axis=-1) / np.sqrt(3))
    assert np.array_equal(pixels(multi.MMaxGradient.invoke(image, se)), full.max(axis=-1))


def test_hue_gradient_takes_the_neighbours_the_erosion_takes():
    # One saturated pixel of another hue, and a structuring element that only looks east.
    hsy = np.zeros((5, 5, 3))
    hsy[..., 1] = 1.0
    hsy[2, 3, 0] = 0.5
    east = FlatSE(3, 1, Point(1, 0))
    east.setXYBoolean(1, 0, True)
    east.setXYBoolean(2, 0, True)
    got = doubles(multi.MHSYMaxGradient.invoke(double_image(hsy), east))
    assert np.flatnonzero(got[2]).tolist() == [2, 3]


def test_floating_morphology_samples_bilinearly():
    from morpha.algorithms.mm.gray.floating.GFloatingDilation import GFloatingDilation
    from morpha.algorithms.mm.gray.floating.GFloatingErosion import GFloatingErosion
    from morpha.util.se.FloatingFlatSE import FloatingFlatSE

    f = RNG.random((12, 15))
    y, x = np.mgrid[0:12, 0:15].astype(float)
    se = FloatingFlatSE.circle(2, 16)
    for op, sign, pick in [(GFloatingDilation, -1, np.fmax), (GFloatingErosion, 1, np.fmin)]:
        # A dilation samples behind each offset and an erosion ahead of it.
        samples = [
            ndi.map_coordinates(
                f, [y + sign * p.y, x + sign * p.x], order=1, mode="constant", cval=np.nan
            )
            for p in se.getCoords()
        ]
        got = doubles(op.invoke(double_image(f), se))
        np.testing.assert_allclose(got, pick.reduce(samples), atol=1e-12)


def test_area_limits_zeroes_flat_zones_outside_the_range():
    from morpha.algorithms.experimental import AreaLimits

    measure = reference("skimage.measure")
    f = (RNG.integers(1, 4, (13, 16)) * 60).astype(np.uint8)
    zones = measure.label(f, connectivity=2, background=-1)
    size = np.bincount(zones.ravel())[zones]
    got = pixels(AreaLimits.invoke(byte_image(f), 8, 3))
    assert np.array_equal(got, np.where((size < 3) | (size > 8), 0, f))


def test_weird_takes_the_minimum_where_the_median_is_larger():
    from morpha.algorithms.experimental import Weird

    f = RNG.random((13, 16))

    def rule(window):
        inside = np.sort(window[~np.isnan(window)])
        centre = window[4]
        return inside[0] if inside[inside.size // 2] > centre else centre

    want = ndi.generic_filter(f, rule, size=3, mode="constant", cval=np.nan)
    got = doubles(Weird.invoke(double_image(f), FlatSE.square(3)))
    np.testing.assert_allclose(got, want)
