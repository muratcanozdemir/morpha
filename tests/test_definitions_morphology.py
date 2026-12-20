"""Morphological operators against brute-force definitions and the laws they must obey."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from _images import bools, byte_image, doubles, mask_image, pixels

from morpha import BooleanImage, GlobalException, Point
from morpha.algorithms.mm import binary, gray, multi
from morpha.algorithms.mm.binary import attribute as battribute
from morpha.algorithms.mm.binary import geo as bgeo
from morpha.algorithms.mm.binary import path as bpath
from morpha.algorithms.mm.gray import adaptive, connected, floating, geo, nonflat
from morpha.algorithms.mm.gray.connected.attribute.Area import Area
from morpha.util.ordering.Lexico import Lexico
from morpha.util.se import FlatSE, NonFlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE

RNG = np.random.default_rng(11)
F = RNG.integers(0, 256, (9, 11))
G = RNG.integers(0, 256, (9, 11))
C = RNG.integers(0, 256, (9, 11, 3))
M = RNG.random((9, 11)) < 0.55


def asymmetric() -> FlatSE:
    """An L of four pixels with the centre at its top left."""
    se = FlatSE(3, 3, Point(0, 0))
    se.fillBoolean(False)
    for x, y in [(0, 0), (1, 0), (2, 0), (0, 2)]:
        se.setXYBoolean(x, y, True)
    return se


SHAPES = {
    "square": lambda: FlatSE.square(3),
    "cross": lambda: FlatSE.cross(5),
    "line": lambda: FlatSE.hLine(5),
    "off-centre box": lambda: FlatSE.square(3, 0, 0),
    "asymmetric": asymmetric,
}


def byte(values):
    return byte_image(values)


def extremum(f, se, pick, sign):
    """``pick`` of ``f`` at the offsets (times ``sign``) that fall inside the image."""
    out = f.copy()
    ydim, xdim = f.shape
    for y, x in product(range(ydim), range(xdim)):
        values = [
            f[y + sign * p.y, x + sign * p.x]
            for p in se.getCoords()
            if 0 <= y + sign * p.y < ydim and 0 <= x + sign * p.x < xdim
        ]
        if values:
            out[y, x] = pick(values)
    return out


@pytest.mark.parametrize("shape", ["square", "cross", "line"])
def test_gray_and_binary_match_brute_force(shape):
    se = SHAPES[shape]()
    np.testing.assert_array_equal(
        pixels(gray.GErosion.invoke(byte(F), se)), extremum(F, se, min, 1)
    )
    np.testing.assert_array_equal(
        pixels(gray.GDilation.invoke(byte(F), se)), extremum(F, se, max, 1)
    )
    np.testing.assert_array_equal(
        bools(binary.BErosion.invoke(mask_image(M), se)), extremum(M, se, min, 1)
    )
    np.testing.assert_array_equal(
        bools(binary.BDilation.invoke(mask_image(M), se)), extremum(M, se, max, 1)
    )


def flat_pairs():
    """(name, operator) for every opening and closing with a flat element."""
    return {
        "binary": (
            lambda se: bools(binary.BOpening.invoke(mask_image(M), se)),
            lambda se: bools(binary.BClosing.invoke(mask_image(M), se)),
            M,
        ),
        "gray": (
            lambda se: pixels(gray.GOpening.invoke(byte(F), se)),
            lambda se: pixels(gray.GClosing.invoke(byte(F), se)),
            F,
        ),
    }


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("family", ["binary", "gray"])
def test_opening_below_and_closing_above(family, shape):
    opening, closing, f = flat_pairs()[family]
    se = SHAPES[shape]()
    assert (opening(se) <= f).all()
    assert (closing(se) >= f).all()


@pytest.mark.parametrize("shape", SHAPES)
def test_vector_opening_below_and_closing_above(shape):
    se = SHAPES[shape]()
    key = lambda v: tuple(v.tolist())  # noqa: E731
    opened = pixels(multi.MOpening.invoke(byte(C), se, Lexico()))
    closed = pixels(multi.MClosing.invoke(byte(C), se, Lexico()))
    for y, x in product(range(9), range(11)):
        assert key(opened[y, x]) <= key(C[y, x]) <= key(closed[y, x]), (x, y)


@pytest.mark.parametrize("radius", [1, 2])
def test_floating_and_nonflat_opening_and_closing(radius):
    se = FloatingFlatSE.circle(radius, 8 * radius)
    # Interpolated samples are not adjoint, so only the order of the two is a law.
    opened = pixels(floating.GFloatingOpening.invoke(byte(F), se)).astype(int)
    closed = pixels(floating.GFloatingClosing.invoke(byte(F), se)).astype(int)
    assert (opened <= closed).all()
    cone = NonFlatSE.cylinder(radius, 0.1)
    middle = F // 2 + 64
    assert (pixels(nonflat.GNFOpening.invoke(byte(middle), cone)) <= middle).all()
    assert (pixels(nonflat.GNFClosing.invoke(byte(middle), cone)) >= middle).all()


@pytest.mark.parametrize("shape", SHAPES)
def test_derived_operators(shape):
    se = SHAPES[shape]()
    f = byte(F)
    dilation = pixels(gray.GDilation.invoke(f, se))
    erosion = pixels(gray.GErosion.invoke(f, se))
    clip = lambda a: np.clip(a, 0, 255)  # noqa: E731
    np.testing.assert_array_equal(pixels(gray.GGradient.invoke(f, se)), clip(dilation - erosion))
    np.testing.assert_array_equal(pixels(gray.GInternGradient.invoke(f, se)), clip(F - erosion))
    np.testing.assert_array_equal(pixels(gray.GExternGradient.invoke(f, se)), clip(dilation - F))
    np.testing.assert_array_equal(
        pixels(gray.GTopHat.invoke(f, se)), F - pixels(gray.GOpening.invoke(f, se))
    )
    np.testing.assert_array_equal(
        pixels(gray.GBotHat.invoke(f, se)), pixels(gray.GClosing.invoke(f, se)) - F
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_binary_derived_operators(shape):
    se = SHAPES[shape]()
    m = mask_image(M)
    dilation = bools(binary.BDilation.invoke(m, se))
    erosion = bools(binary.BErosion.invoke(m, se))
    np.testing.assert_array_equal(bools(binary.BGradient.invoke(m, se)), dilation & ~erosion)
    np.testing.assert_array_equal(bools(binary.BInternGradient.invoke(m, se)), M & ~erosion)
    np.testing.assert_array_equal(bools(binary.BExternGradient.invoke(m, se)), dilation & ~M)
    np.testing.assert_array_equal(
        bools(binary.BTopHat.invoke(m, se)), M & ~bools(binary.BOpening.invoke(m, se))
    )
    np.testing.assert_array_equal(
        bools(binary.BBotHat.invoke(m, se)), bools(binary.BClosing.invoke(m, se)) & ~M
    )


def rank_of(f, se, rank):
    ydim, xdim = f.shape
    out = np.zeros_like(f)
    for y, x in product(range(ydim), range(xdim)):
        values = sorted(
            f[y + p.y, x + p.x]
            for p in se.getCoords()
            if 0 <= y + p.y < ydim and 0 <= x + p.x < xdim
        )
        out[y, x] = values[rank * len(values) // len(se.getCoords())]
    return out


def test_rank_filter_extremes_are_erosion_and_dilation():
    se = FlatSE.square(3)
    np.testing.assert_array_equal(
        pixels(gray.GRankFilter.invoke(byte(F), se, 0)), extremum(F, se, min, 1)
    )
    inner = pixels(gray.GRankFilter.invoke(byte(F), se, 4))[1:-1, 1:-1]
    np.testing.assert_array_equal(inner, rank_of(F, se, 4)[1:-1, 1:-1])


def reconstruct(marker, mask, step=None):
    """Geodesic dilation by the 3x3 square until nothing changes."""
    square = FlatSE.square(3)
    current = np.minimum(marker, mask)
    while True:
        following = np.minimum(extremum(current, square, max, 1), mask)
        if np.array_equal(following, current):
            return current
        current = following


def test_reconstructions():
    se, square = FlatSE.square(3), FlatSE.square(3)
    low, high = np.minimum(F, G), np.maximum(F, G)
    expected = reconstruct(low, F)
    for result in (
        geo.GReconstructionByDilation.invoke(byte(low), square, byte(F)),
        geo.FastGrayReconstruction.invoke(byte(low), byte(F), 8, False),
    ):
        np.testing.assert_array_equal(pixels(result), expected)
    dual = 255 - reconstruct(255 - high, 255 - F)
    for result in (
        geo.GReconstructionByErosion.invoke(byte(high), square, byte(F)),
        geo.FastGrayReconstruction.invoke(byte(high), byte(F), 8, True),
    ):
        np.testing.assert_array_equal(pixels(result), dual)
    np.testing.assert_array_equal(
        pixels(geo.GOpeningByReconstruction.invoke(byte(F), se)),
        reconstruct(extremum(F, se, min, 1), F),
    )
    np.testing.assert_array_equal(
        pixels(geo.GClosingByReconstruction.invoke(byte(F), se)),
        255 - reconstruct(255 - extremum(F, se, max, 1), 255 - F),
    )


@pytest.mark.parametrize("h", [1, 20, 90])
def test_h_minima_and_regional_extrema(h):
    flat = F // 40 * 40
    np.testing.assert_array_equal(
        pixels(geo.GHMinima.invoke(byte(flat), h)),
        255 - reconstruct(255 - np.minimum(flat + h, 255), 255 - flat),
    )
    maxima = bools(geo.GRegionalMaxima.invoke(byte(flat)))
    np.testing.assert_array_equal(maxima, flat > reconstruct(np.maximum(flat - 1, 0), flat))
    minima = bools(geo.GRegionalMinima.invoke(byte(flat)))
    inverted = 255 - flat
    np.testing.assert_array_equal(
        minima, inverted > reconstruct(np.maximum(inverted - 1, 0), inverted)
    )


def components(mask, connectivity=8):
    ydim, xdim = mask.shape
    seen = np.zeros_like(mask)
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        region = [(x, y)]
        for u, v in region:
            for dx, dy in product((-1, 0, 1), repeat=2):
                if connectivity == 4 and dx and dy:
                    continue
                a, b = u + dx, v + dy
                if 0 <= a < xdim and 0 <= b < ydim and mask[b, a] and not seen[b, a]:
                    seen[b, a] = True
                    region.append((a, b))
        yield region


def area_opening(f, area):
    out = np.zeros_like(f)
    for level in range(1, 256):
        for region in components(f >= level):
            if len(region) >= area:
                for x, y in region:
                    out[y, x] = level
    return out


@pytest.mark.parametrize("area", [1, 4, 12])
def test_area_openings_and_closings(area):
    np.testing.assert_array_equal(
        pixels(connected.GAreaOpening.invoke(byte(F), area)), area_opening(F, area)
    )
    np.testing.assert_array_equal(
        pixels(connected.GAreaClosing.invoke(byte(F), area)), 255 - area_opening(255 - F, area)
    )
    kept = bools(battribute.BAreaOpening.invoke(mask_image(M), area))
    expected = np.zeros_like(M)
    for region in components(M):
        for x, y in region:
            expected[y, x] = len(region) >= area
    np.testing.assert_array_equal(kept, expected)
    np.testing.assert_array_equal(
        bools(battribute.BAreaClosing.invoke(mask_image(~M), area)), ~expected
    )


@pytest.mark.parametrize("area", [2, 6])
def test_max_tree_area_filters_are_area_openings(area):
    for name in ("GMaxTreeIncrAttrOpening", "GMaxTreeNonIncrAttrOpening"):
        result = getattr(connected, name).invoke(byte(F), Area(area))
        np.testing.assert_array_equal(pixels(result), area_opening(F, area), err_msg=name)
    for name in ("GMaxTreeIncrAttrClosing", "GMaxTreeNonIncrAttrClosing"):
        result = getattr(connected, name).invoke(byte(F), Area(area))
        np.testing.assert_array_equal(
            pixels(result), 255 - area_opening(255 - F, area), err_msg=name
        )


def test_fill_hole_and_border_objects():
    expected_holes = np.zeros_like(M)
    for region in components(~M, 4):
        if all(0 < x < 10 and 0 < y < 8 for x, y in region):
            for x, y in region:
                expected_holes[y, x] = True
    np.testing.assert_array_equal(bools(bgeo.BFillHole.invoke(mask_image(M))), M | expected_holes)
    expected = np.zeros_like(M)
    for region in components(M):
        if all(0 < x < 10 and 0 < y < 8 for x, y in region):
            for x, y in region:
                expected[y, x] = True
    np.testing.assert_array_equal(bools(bgeo.BClearBorderObjects.invoke(mask_image(M))), expected)


@pytest.mark.parametrize("length", [2, 3, 5])
def test_path_openings_keep_long_paths(length):
    opened = bools(bpath.BPathOpening.invoke(mask_image(M), length))
    assert (opened <= M).all()
    np.testing.assert_array_equal(
        opened, bools(bpath.BPathOpening.invoke(mask_image(opened), length))
    )
    line = np.zeros((7, 7), bool)
    line[3, :length] = True
    np.testing.assert_array_equal(bools(bpath.BPathOpening.invoke(mask_image(line), length)), line)
    assert not bools(bpath.BPathOpening.invoke(mask_image(line), length + 1)).any()


@pytest.mark.parametrize("distance, norm", [(0, np.max), (1, np.sum)])
def test_distance_transform(distance, norm):
    result = pixels(binary.DistanceTransform.invoke(mask_image(M), distance))
    # Outside the image counts as background.
    background = np.argwhere(~np.pad(M, 1))
    expected = np.zeros(M.shape, int)
    for y, x in np.argwhere(M):
        expected[y, x] = norm(np.abs(background - (y + 1, x + 1)), axis=1).min()
    np.testing.assert_array_equal(result, expected)


def test_euclidean_distance_transform():
    result = doubles(binary.EuclideanDistanceTransform.invoke(mask_image(M)))
    # Outside the image counts as background.
    background = np.argwhere(~np.pad(M, 1))
    expected = np.zeros(M.shape)
    for y, x in np.argwhere(M):
        expected[y, x] = np.sqrt(((background - (y + 1, x + 1)) ** 2).sum(axis=1).min())
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_euclidean_distance_transform_is_not_capped():
    wide = np.ones((3, 700), dtype=bool)
    result = doubles(binary.EuclideanDistanceTransform.invoke(mask_image(wide)))
    assert result.max() == 2.0
    tall = np.ones((600, 600), dtype=bool)
    assert doubles(binary.EuclideanDistanceTransform.invoke(mask_image(tall))).max() == 300.0


def test_euclidean_distance_transform_channels_and_empty():
    both = np.stack([M, ~M], axis=-1)
    img = BooleanImage(both.shape[1], both.shape[0], 2)
    img.setBooleanArray(both.reshape(-1))
    out = doubles(binary.EuclideanDistanceTransform.invoke(img))
    for c, mask in enumerate((M, ~M)):
        np.testing.assert_array_equal(
            out[:, :, c], doubles(binary.EuclideanDistanceTransform.invoke(mask_image(mask)))
        )
    assert not doubles(binary.EuclideanDistanceTransform.invoke(mask_image(~np.ones_like(M)))).any()


def test_signed_euclidean_distance_transform():
    result = doubles(binary.SignedEuclideanDistanceTransform.invoke(mask_image(M)))
    padded = np.pad(M, 1)
    background = np.argwhere(~padded)
    foreground = np.argwhere(M) + 1
    expected = np.zeros(M.shape)
    for y, x in np.ndindex(M.shape):
        if M[y, x]:
            expected[y, x] = np.sqrt(((background - (y + 1, x + 1)) ** 2).sum(axis=1).min())
        else:
            expected[y, x] = -np.sqrt(((foreground - (y + 1, x + 1)) ** 2).sum(axis=1).min())
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    assert (np.sign(result) == np.where(M, 1, -1)).all()


def test_signed_euclidean_distance_transform_channels_and_empty():
    both = np.stack([M, ~M], axis=-1)
    img = BooleanImage(both.shape[1], both.shape[0], 2)
    img.setBooleanArray(both.reshape(-1))
    out = doubles(binary.SignedEuclideanDistanceTransform.invoke(img))
    for c, mask in enumerate((M, ~M)):
        np.testing.assert_array_equal(
            out[:, :, c],
            doubles(binary.SignedEuclideanDistanceTransform.invoke(mask_image(mask))),
        )
    with pytest.raises(GlobalException):
        binary.SignedEuclideanDistanceTransform.invoke(mask_image(np.zeros_like(M)))


def test_adaptive_operators():
    ses = adaptive.ComputeSEs.invoke(byte(F), 3)
    eroded = pixels(adaptive.AErosion.invoke(byte(F), ses))
    dilated = pixels(adaptive.ADilation.invoke(byte(F), ses))
    assert (eroded <= F).all() and (dilated >= F).all()
    assert (pixels(adaptive.AOpening.invoke(byte(F), ses)) <= F).all()
    assert (pixels(adaptive.AClosing.invoke(byte(F), ses)) >= F).all()


def test_dmp_and_simple_combinations():
    f = byte(F)
    se = FlatSE.square(3)
    dilation, erosion = extremum(F, se, max, 1), extremum(F, se, min, 1)
    np.testing.assert_array_equal(
        pixels(gray.GLaplacian.invoke(f, se)), np.abs((dilation - F) - (F - erosion))
    )
    top = F - pixels(gray.GOpening.invoke(f, se))
    bottom = pixels(gray.GClosing.invoke(f, se)) - F
    np.testing.assert_array_equal(
        pixels(gray.GContrastEnhancement.invoke(f, se)),
        np.clip(np.clip(F + top, 0, 255) - bottom, 0, 255),
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_vector_operators_on_one_band_are_the_gray_ones(shape):
    se = SHAPES[shape]()
    band = byte(F[:, :, None])
    for vector, scalar in ((multi.MErosion, gray.GErosion), (multi.MDilation, gray.GDilation)):
        np.testing.assert_array_equal(
            pixels(vector.invoke(band, se, Lexico())), pixels(scalar.invoke(band, se))
        )


def test_vector_leveling_on_one_band_stays_between_image_and_marker():
    f, marker = byte(F[:, :, None]), byte(G[:, :, None])
    out = pixels(multi.MLambdaLeveling.invoke(f, marker, FlatSE.square(3), Lexico(), 0))
    assert (out >= np.minimum(F, G)).all()
    assert (out <= np.maximum(F, G)).all()


def test_reconstruction_rejects_an_unknown_connectivity():
    with pytest.raises(GlobalException):
        geo.FastGrayReconstruction.invoke(byte(F), byte(F), 6, False)
