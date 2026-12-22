"""Further operators, attributes and measures recomputed with the ecosystem's libraries."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import byte_image, double_image, doubles, mask_image, pixels

from morpha import Point
from morpha.algorithms import conversion, texture
from morpha.algorithms.mm import multi
from morpha.algorithms.io.LoadRAW import LoadRAW
from morpha.algorithms.mm.gray.connected import attribute as attributes
from morpha.algorithms.mm.multi.connected.attribute.MultiSdev import MultiSdev
from morpha.algorithms.mm.gray.floating.FloatingCovariance import FloatingCovariance
from morpha.algorithms.mm.gray.floating.FloatingOpeningBasedCovariance import (
    FloatingOpeningBasedCovariance,
)
from morpha.algorithms.shape.ConvexPerimeterRatio import ConvexPerimeterRatio
from morpha.util.ordering import Lexico
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE

ndi = reference("scipy.ndimage")
measure = reference("skimage.measure")
morphology = reference("skimage.morphology")

RNG = np.random.default_rng(71)
SQUARE = np.ones((3, 3), dtype=bool)


def smooth(shape=(18, 21)) -> np.ndarray:
    f = ndi.gaussian_filter(RNG.random(shape), 1.2)
    return (np.round((f - f.min()) / np.ptp(f) * 12) * 20).astype(np.uint8)


def pair(dy, dx, i):
    out = np.zeros((2 * i + 1,) * 2, dtype=bool)
    out[i - i * dy, i - i * dx] = out[i + i * dy, i + i * dx] = True
    return out


def opening(f, fp):
    eroded = ndi.grey_erosion(f, footprint=fp, mode="constant", cval=255)
    return ndi.grey_dilation(eroded, footprint=fp, mode="constant", cval=0)


def closing(f, fp):
    dilated = ndi.grey_dilation(f, footprint=fp, mode="constant", cval=0)
    return ndi.grey_erosion(dilated, footprint=fp, mode="constant", cval=255)


# -- colour -------------------------------------------------------------------


def test_angle_as_hue():
    skcolor = reference("skimage.color")
    f = RNG.random((5, 6))
    rgb = pixels(conversion.Angular2Color.invoke(double_image(f))) / 255
    # A quarter turn back, at fixed saturation and luma; HSY and HSV hues differ a little.
    turn = np.angle(np.exp(2j * np.pi * (skcolor.rgb2hsv(rgb)[..., 0] - (f - 0.25))))
    assert np.abs(turn).max() < 2 * np.pi * 0.03


def test_lab_distance_from_a_colour():
    skcolor = reference("skimage.color")
    rgb = (0.8, 0.4, 0.2)

    def scaled(colour):
        return skcolor.rgb2lab(colour) * [2.55, 1, 1] + [0, 128, 128]

    f = RNG.integers(0, 256, (5, 6, 3)).astype(np.uint8)
    colour = np.array([int(v * 255) / 255 for v in rgb])
    want = np.linalg.norm(scaled(f / 255) - scaled(colour), axis=-1)
    got = doubles(conversion.EuclideanDistanceFromLABColor.invoke(byte_image(f), *rgb))
    np.testing.assert_allclose(got, want / 255 / np.sqrt(3), atol=1e-4)


def test_hsy_distance_weighs_hue_by_saturation():
    r, g, b = rgb = (0.1, 0.7, 0.3)
    hsy = RNG.random((5, 6, 3))
    hue = np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b) / (2 * np.pi) % 1
    luma = np.dot(rgb, [0.299, 0.587, 0.114])
    h, s, y = np.moveaxis(hsy, -1, 0)
    around = np.abs(np.angle(np.exp(2j * np.pi * (h - hue)))) / (2 * np.pi)
    weight = 1 / (1 + np.exp(-10 * (s - 0.35)))
    want = np.where((y <= 0.1) | (s <= 0.1), 1, around * weight + np.abs(y - luma) * (1 - weight))
    got = doubles(conversion.DistanceFromHSYColor.invoke(double_image(hsy), *rgb))
    np.testing.assert_allclose(got, want, atol=1e-6)


# -- vector residues and profiles --------------------------------------------


def test_vector_residues_occo_and_profile():
    palette = np.array([[0, 0, 0], [0, 9, 0], [3, 0, 7], [3, 1, 0], [200, 0, 0]], np.uint8)
    r = np.minimum(smooth() // 50, 4).astype(np.uint8)
    image, se, order = byte_image(palette[r]), FlatSE.square(3), Lexico()
    f = palette[r].astype(int)
    opened, closed = opening(r, SQUARE), closing(r, SQUARE)
    for op, want in [(multi.MTopHat, opened), (multi.MBotHat, closed)]:
        assert np.array_equal(pixels(op.invoke(image, se, order)), np.abs(f - palette[want]))
    both = palette[closing(opened, SQUARE)] / 255 + palette[opening(closed, SQUARE)] / 255
    # Rounded to the image's grey levels.
    got = doubles(multi.MOCCO.invoke(image, se, order))
    np.testing.assert_allclose(got, both / 2, atol=0.5 / 255 + 1e-12)

    frames = multi.MDMP.invoke(image, 2, order)
    cross = ndi.generate_binary_structure(2, 1)
    for offset, first, method in [
        (2, ndi.grey_erosion, "dilation"),
        (0, ndi.grey_dilation, "erosion"),
    ]:
        marker, previous = r, f
        for i in range(2):
            marker = first(marker, footprint=cross, mode="nearest")
            rebuilt = morphology.reconstruction(marker, r, method, SQUARE).astype(int)
            current = palette[rebuilt].astype(int)
            assert np.array_equal(pixels(frames[offset + i]), np.abs(current - previous))
            previous = current


# -- covariances --------------------------------------------------------------


def test_horizontal_covariance():
    f = smooth()
    got = texture.HorizontalMorphologicalCovariance.invoke(byte_image(f), 3, 0)
    want = [op(f, pair(0, 1, i)).sum() / f.sum() for op in (opening, closing) for i in (1, 2, 3)]
    np.testing.assert_allclose(got, want)


def test_line_granulometry_of_a_valuation():
    f = smooth()
    got = texture.SpatialLineGranulometry.invoke(byte_image(f), 2, 0)
    for i in (1, 2):
        line = np.ones((1, 2 * i + 1), dtype=bool)
        # The openings of every length come first, then the closings.
        want = [op(f, line).sum() / f.sum() for op in (opening, closing)]
        np.testing.assert_allclose([got[i - 1], got[i + 1]], want)


def test_spatial_covariance_of_moments():
    f = smooth()

    def nu(g):
        return measure.moments_normalized(measure.moments_central(g / 255, order=2), 2)[0, 2]

    got = texture.SpatialMorphologicalCovariance.invoke(byte_image(f), 2, 2, 0)
    for direction, (dy, dx) in enumerate([(1, 0), (1, 1), (0, 1), (-1, 1)]):
        for i in (1, 2):
            eroded = ndi.grey_erosion(f, footprint=pair(dy, dx, i), mode="constant", cval=0)
            assert got[direction * 2 + i - 1] == pytest.approx(nu(eroded) / nu(f))


@pytest.mark.parametrize("opened", [False, True])
def test_floating_covariances(opened):
    f = RNG.random((12, 15))
    y, x = np.mgrid[0:12, 0:15].astype(float)

    def sample(g, se, sign, outside):
        return [
            ndi.map_coordinates(
                g, [y + sign * p.y, x + sign * p.x], order=1, mode="constant", cval=outside
            )
            for p in se.getCoords()
        ]

    op = FloatingOpeningBasedCovariance if opened else FloatingCovariance
    got = op.invoke(double_image(f), 2, 1)
    for i, radius in enumerate((1, 2)):
        se = FloatingFlatSE.circle(radius, radius * 8)
        if opened:
            eroded = np.fmin.reduce(sample(f, se, 1, np.nan))
            result = np.fmax.reduce(sample(eroded, se, -1, np.nan))
        else:
            # Beyond the image is background.
            padded = np.pad(f, radius)
            py, px = np.mgrid[0 : padded.shape[0], 0 : padded.shape[1]].astype(float)
            result = np.fmin.reduce(
                [
                    ndi.map_coordinates(
                        padded, [py + p.y, px + p.x], order=1, mode="constant", cval=np.nan
                    )
                    for p in se.getCoords()
                ]
            )[radius:-radius, radius:-radius]
        assert got[i] == pytest.approx(result.sum() / f.sum())


# -- attributes of connected components --------------------------------------


def region(shape=(9, 11), cdim=3):
    f = RNG.integers(0, 256, (*shape, cdim)).astype(np.uint8)
    mask = RNG.random(shape) < 0.3
    mask[0, 0] = True
    points = [Point(int(x), int(y)) for y, x in zip(*np.nonzero(mask))]
    return byte_image(f if cdim > 1 else f[..., 0]), f[mask].astype(float), points


def passes(cls, value, image, points, *extra):
    """The attribute accepts thresholds just below ``value`` and none just above."""
    margin = 1e-6 * max(1.0, abs(value))
    assert cls(value - margin, *extra).test(points, image), value
    assert not cls(value + margin, *extra).test(points, image), value


def test_grey_entropy():
    stats = reference("scipy.stats")
    image, values, points = region(cdim=1)
    counts = np.bincount(values[:, 0].astype(int), minlength=256)
    passes(attributes.Entropy, stats.entropy(counts, base=2), image, points)


def test_vector_attributes():
    image, values, points = region()
    edges = np.ptp(values, axis=0)
    centre = values.mean(axis=0)
    distance = np.linalg.norm(values - centre, axis=1)
    passes(attributes.GeometricVolume, np.prod(edges), image, points)
    passes(attributes.HyperRectangleEdgeDifference, np.ptp(edges), image, points)
    passes(attributes.SphereRadius, distance.max(), image, points)
    passes(MultiSdev, distance.mean(), image, points)


@pytest.mark.parametrize("order", range(1, 8))
def test_vector_invariant_moments_match_hu(order):
    image, values, points = region()
    weight = np.zeros((9, 11))
    for p, v in zip(points, values):
        weight[p.y, p.x] = np.linalg.norm(v / 255)
    central = measure.moments_central(weight, order=3, spacing=(1, 1))
    # scikit-image indexes moments by (row, column): transpose for (x, y).
    hu = measure.moments_hu(measure.moments_normalized(central.T, 3))
    passes(attributes.MultiInvariantMoment, hu[order - 1], image, points, order)


# -- shape and files ----------------------------------------------------------


def test_convex_perimeter_ratio_of_a_rectangle_is_one():
    mask = np.zeros((12, 14), dtype=bool)
    mask[3:9, 2:11] = True
    assert ConvexPerimeterRatio.invoke(mask_image(mask)) == 1
    mask[3:6, 5:8] = False
    got = ConvexPerimeterRatio.invoke(mask_image(mask))
    boundary = lambda m: (m & ~ndi.binary_erosion(m, SQUARE)).sum()  # noqa: E731
    hull = morphology.convex_hull_image(mask)
    assert got == pytest.approx(boundary(hull) / boundary(mask), rel=0.05)


def test_raw_text_matches_numpy(tmp_path):
    f = RNG.integers(0, 256, (6, 7))
    path = tmp_path / "raw.txt"
    np.savetxt(path, f, fmt="%d", delimiter=",")
    assert np.array_equal(pixels(LoadRAW.invoke(str(path))), f)


def test_saturation_weighted_gradient_takes_the_neighbours_the_erosion_takes():
    # One saturated pixel of another hue, and a structuring element that only looks east.
    hsy = np.zeros((5, 5, 3))
    hsy[..., 1] = 1.0
    hsy[2, 3, 0] = 0.5
    east = FlatSE(3, 1, Point(1, 0))
    east.setXYBoolean(1, 0, True)
    east.setXYBoolean(2, 0, True)
    got = doubles(multi.MSaturationWeightedColorGradient.invoke(double_image(hsy), east))
    assert np.flatnonzero(got[2]).tolist() == [2, 3]
