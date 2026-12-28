"""Images, structuring elements, tools and orderings against their definitions."""

from __future__ import annotations

import math
import warnings
from itertools import product

import numpy as np
import pytest

from morpha import (
    BooleanImage,
    ByteImage,
    DoubleImage,
    GlobalException,
    IntegerImage,
    from_numpy,
)
from morpha._numerics import Point, Point2D
from morpha._validate import requireQuantisedHSY, requireSEGrid
from morpha.util.ordering.BitMix import BitMix
from morpha.util.ordering.CompositeOrdering import CompositeOrdering
from morpha.util.ordering.CustomLexico import CustomLexico
from morpha.util.ordering.LexicoCIELAB import LexicoCIELAB
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE
from morpha.util.se.NonFlatSE import NonFlatSE
from morpha.util.Tools import Tools

CLASSES = [BooleanImage, ByteImage, IntegerImage, DoubleImage]


# ---------------------------------------------------------------------- images
@pytest.mark.parametrize("cls", CLASSES)
def test_a_boolean_is_the_top_or_the_bottom_of_the_range(cls):
    img = cls(3, 2, 2)
    img.fillBoolean(False)
    img.setXYCBoolean(2, 1, 1, True)
    expected = np.zeros((2, 3, 2))
    expected[1, 2, 1] = 1.0
    assert np.array_equal(img.getDoubleArray().reshape(2, 3, 2), expected)
    assert img.getXYCBoolean(2, 1, 1) is True
    assert img.getXYCBoolean(1, 1, 1) is False
    img.setXYCBoolean(2, 1, 1, False)
    assert not img.getDoubleArray().any()
    img.setBooleanArray(np.arange(12) % 2 == 1)
    assert img.getDoubleArray().tolist() == [0.0, 1.0] * 6
    img.fillBoolean(True)
    assert img.getDoubleArray().tolist() == [1.0] * 12


@pytest.mark.parametrize("cls", [ByteImage, IntegerImage, DoubleImage])
def test_byte_accessors_address_one_channel(cls):
    single = cls(3, 2, 1)
    single.fillBoolean(False)
    single.setXYByte(1, 0, 255)
    assert single.getDoubleArray().tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    img = cls(3, 2, 2)
    img.fillBoolean(False)
    img.setXYCByte(2, 1, 1, 255)
    img.setVXYByte(0, 1, np.array([255, 0]))
    levels = img.getDoubleArray().reshape(2, 3, 2)
    assert np.argwhere(levels == 1.0).tolist() == [[1, 0, 0], [1, 2, 1]]
    assert img.getXYCByte(2, 1, 1) == 255
    if cls is not IntegerImage:  # which takes an int as one of its own levels
        img.fill(51)
        assert set(img.getByteArray().tolist()) == {51}


@pytest.mark.parametrize("cls", [IntegerImage, DoubleImage])
def test_int_accessors_address_one_channel(cls):
    img = cls(3, 2, 2)
    before = img.getXYCInt(2, 1, 1)
    img.setXYCInt(2, 1, 1, 12345)
    assert img.getXYCInt(2, 1, 1) == 12345 != before
    assert img.getXYCInt(2, 1, 0) == before
    assert img.getIntArray()[11] == 12345


def test_doubles_are_true_above_zero():
    for value, expected in [(-0.5, False), (0.0, False), (0.5, True), (1.0, True)]:
        double = DoubleImage(1, 1, 1)
        double.setDouble(0, value)
        assert double.getBoolean(0) is expected
        boolean = BooleanImage(1, 1, 1)
        boolean.setDouble(0, value)
        assert boolean.getBoolean(0) is expected


@pytest.mark.parametrize("cls", CLASSES)
def test_set_channel_converts_between_types(cls):
    source_type = ByteImage if cls is not ByteImage else DoubleImage
    source = source_type(3, 2, 1)
    source.setDoubleArray(np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0]))
    for c in range(2):
        img = cls(3, 2, 2)
        img.fillBoolean(False)
        img.setChannel(source, c)
        planes = img.getDoubleArray().reshape(2, 3, 2)
        assert np.array_equal(planes[:, :, c], source.getDoubleArray().reshape(2, 3))
        assert not planes[:, :, 1 - c].any()
    for c in (-1, 2):
        with pytest.raises(GlobalException):
            cls(3, 2, 2).setChannel(source, c)


def test_array_protocol():
    img = ByteImage(3, 2, 1)
    img.fill(7)
    assert np.asarray(img).dtype == np.uint8
    converted = np.asarray(img, dtype=np.float32)
    assert converted.dtype == np.float32 and converted.tolist() == [[7.0] * 3] * 2
    with pytest.raises(ValueError):
        img.__array__(copy=False)
    assert repr(img) == "ByteImage(xdim=3, ydim=2, cdim=1)"


def test_from_numpy_takes_the_whole_int32_range():
    array = np.array([[-(2**31), 2**31 - 1]], dtype=np.int64)
    assert np.array_equal(from_numpy(array).to_numpy(), array)


# ---------------------------------------------------------------------- validators
def test_a_quantised_level_is_below_the_number_of_levels():
    requireQuantisedHSY(np.array([[[15, 3, 3]]]), (16, 4, 4), "quantisation")
    for bad in ([16, 0, 0], [0, 4, 0], [0, 0, -1]):
        with pytest.raises(GlobalException):
            requireQuantisedHSY(np.array([[bad]]), (16, 4, 4), "quantisation")


def test_an_se_grid_has_one_element_per_pixel():
    img = DoubleImage(2, 3, 1)
    requireSEGrid([[None] * 3, [None] * 3], img)
    for bad in ([[None] * 3], [[None] * 3, [None] * 2], [[None] * 3, (None,) * 3]):
        with pytest.raises(GlobalException):
            requireSEGrid(bad, img)


# ---------------------------------------------------------------------- structuring elements
def _offsets(se):
    return {(p.x, p.y) for p in se.getCoords()}


def test_square_sizes_are_odd_and_at_least_three():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert FlatSE.square(3).getXDim() == 3
        assert FlatSE.square(5).getXDim() == 5
    for asked, got in [(1, 3), (2, 3), (4, 5), (6, 7)]:
        with pytest.warns(UserWarning):
            assert FlatSE.square(asked).getXDim() == got


def test_only_a_centred_square_splits_into_lines():
    for x, y in product(range(5), range(5)):
        assert FlatSE.square(5, x, y).BOX is (x == 2 and y == 2)
    assert FlatSE.square(5).BOX is True


@pytest.mark.parametrize(
    "build",
    [
        FlatSE.disk,
        FlatSE.circle,
        lambda r: NonFlatSE.cylinder(r, 1.0),
        lambda r: NonFlatSE.cone(r, 1.0),
        NonFlatSE.Gaussian,
    ],
)
def test_a_radius_below_one_is_one(build):
    one, two = build(1), build(2)
    for radius in (0, -1):
        se = build(radius)
        assert se.getXDim() == one.getXDim() == 3
        assert _offsets(se) == _offsets(one)
    assert two.getXDim() == 5


def test_disk_and_pixel_triplets():
    for r in range(1, 13):
        grid = product(range(-r, r + 1), repeat=2)
        assert _offsets(FlatSE.disk(r)) == {(x, y) for x, y in grid if x * x + y * y <= r * r}
        circle = _offsets(FlatSE.circle(r))
        triplets = FlatSE.pointCouples(r)
        assert len(triplets) == 4 * r
        for se in triplets:
            offsets = _offsets(se)
            assert se.getXDim() == 2 * r + 1
            assert len(offsets) == 3 and (0, 0) in offsets and offsets <= circle
            assert offsets == {(-x, -y) for x, y in offsets}
    for se in FlatSE.pointCouples(0):
        assert se.getXDim() == 3


def test_quarter_arcs_make_up_the_circle():
    for r in (1, 2, 3):
        with pytest.warns(DeprecationWarning):
            arcs = FlatSE.partialArcs(r)
        quarters = [_offsets(se) for se in arcs]
        circle = _offsets(FlatSE.circle(r))
        assert len(quarters) == 4
        assert set().union(*quarters) == circle
        for quarter in quarters:
            assert (0, 0) in quarter and len(quarter) == 1 + 2 * r
        assert all(se.getXDim() == 2 * r + 1 for se in arcs)


def test_lines_of_a_rectangle_keep_its_centre():
    se = FlatSE(5, 3, Point(1, 2))
    se.fillBoolean(True)
    se.BOX = True
    assert _offsets(se.getHLine()) == {(x, 0) for x in range(-1, 4)}
    assert _offsets(se.getVLine()) == {(0, y) for y in range(-2, 1)}


def test_box_of_an_image_is_centred():
    weights = DoubleImage(7, 5, 1)
    se = NonFlatSE.box(weights)
    assert (se.center.x, se.center.y) == (3, 2)
    se = NonFlatSE.box(7, 5, 0.25)
    assert (se.center.x, se.center.y) == (3, 2)
    offsets = [(p.x, p.y) for p in se.getCoords()]
    assert offsets[0] == (0, 0)
    assert set(offsets) == set(product(range(-3, 4), range(-2, 3)))


@pytest.mark.parametrize("r", [1, 2, 3])
def test_non_flat_weights(r):
    size = 2 * r + 1
    x, y = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    dist = np.hypot(x, y)

    cylinder = NonFlatSE.cylinder(r, 0.5)
    values = cylinder.getDoubleArray().reshape(size, size)
    assert _offsets(cylinder) == _offsets(FlatSE.circle(r))
    assert np.all(values[~np.isnan(values)] == 0.5)

    cone = NonFlatSE.cone(r, 0.5).getDoubleArray().reshape(size, size)
    far = math.hypot(r, r)
    np.testing.assert_allclose(cone, np.where(dist <= r, 0.5 * (far - dist) / far, np.nan))

    gauss = NonFlatSE.Gaussian(r)
    expected = np.exp(-(dist**2) / (2 * (r / 3) ** 2))
    np.testing.assert_allclose(
        gauss.getDoubleArray().reshape(size, size), expected / expected.sum()
    )
    assert (gauss.center.x, gauss.center.y) == (r, r)


def test_floating_circle_and_its_reflection():
    se = FloatingFlatSE.circle(2, 12)
    angles = 2 * math.pi * np.arange(12) / 12
    points = np.array([(p.x, p.y) for p in se.getCoords()])
    np.testing.assert_allclose(points, np.c_[-2 * np.sin(angles), 2 * np.cos(angles)], atol=1e-12)
    assert se.center == Point2D(0.0, 0.0)
    # Whole coordinates are exact, so that no interpolation happens on them.
    assert points[0].tolist() == [0.0, 2.0] and points[3].tolist() == [-2.0, 0.0]
    se.center = Point2D(0.5, 0.25)
    mirrored = se.reflection()
    assert mirrored.center == Point2D(-0.5, -0.25)
    np.testing.assert_array_equal([(p.x, p.y) for p in mirrored.getCoords()], -points)


# ---------------------------------------------------------------------- tools
def test_compare_within_an_epsilon():
    assert Tools.cmpr(1e-8, 0.0) == 0 == Tools.cmpr(0.0, 1e-8)
    assert Tools.cmpr(2e-8, 0.0) == 1 == -Tools.cmpr(0.0, 2e-8)


def test_angle_between_three_points():
    grid = [Point(x, y) for x, y in product(range(-2, 3), repeat=2)]
    b = Point(0, 0)
    for a, c in product(grid, grid):
        if (a.x, a.y) == (0, 0) or (c.x, c.y) == (0, 0):
            continue
        # Signed angle from b->c to b->a, positive where the cross product is.
        cross = a.x * c.y - a.y * c.x
        dot = a.x * c.x + a.y * c.y
        expected = math.floor(math.degrees(math.atan2(cross, dot)) + 0.5)
        assert Tools.getAngleABC(a, b, c) == expected


def test_line_between_two_pixels():
    for dx, dy in product(range(-5, 6), repeat=2):
        line = [(p.x, p.y) for p in Tools.drawLine(Point(1, 2), Point(1 + dx, 2 + dy))]
        assert line[0] == (1, 2) and line[-1] == (1 + dx, 2 + dy)
        assert len(line) == max(abs(dx), abs(dy)) + 1
        for (x0, y0), (x1, y1) in zip(line, line[1:]):
            assert max(abs(x1 - x0), abs(y1 - y0)) == 1
        # Each pixel is within half a pixel of the segment along the minor axis.
        for x, y in line:
            off = abs((x - 1) * dy - (y - 2) * dx)
            assert 2 * off <= max(abs(dx), abs(dy))


@pytest.mark.parametrize("dims", [(7, 7), (9, 6), (6, 9)])
def test_volumes_of_discs_and_sectors(dims):
    xdim, ydim = dims
    img = DoubleImage(xdim, ydim, 1)
    values = np.random.default_rng(3).random((ydim, xdim))
    img.setDoubleArray(values.ravel())
    cx, cy = xdim // 2, ydim // 2
    x, y = np.meshgrid(np.arange(xdim), np.arange(ydim))

    dist = np.hypot(x - cx, y - cy)
    for i in range(3):
        radius = (i + 1) * min(cx, cy) // 3
        inside = dist <= radius if i < 2 else np.full(dist.shape, True)
        assert Tools.circularVolume(img, 0, i, 3) == pytest.approx(values[inside].sum())

    # With three sectors no pixel direction lies on a boundary.
    angle = np.arctan2(cy - y, x - cx) % math.pi
    for i in range(3):
        sector = (x >= cx) & (angle >= i * math.pi / 3) & (angle < (i + 1) * math.pi / 3)
        assert Tools.regularAngularVolumes(img, i, 3) == pytest.approx(values[sector].sum())


def test_images_of_different_sizes_cannot_be_counted():
    assert Tools.numberOfDifferentPixels(ByteImage(2, 2, 1), ByteImage(3, 2, 1)) == -1


# ---------------------------------------------------------------------- orderings
class _Fixed:
    def __init__(self, value):
        self.value = value

    def compare(self, v1, v2):
        return self.value


def test_composite_ordering_is_a_majority_vote():
    for votes in product((-1, 0, 1), repeat=3):
        total = sum(votes)
        if total:
            expected = 1 if total > 0 else -1
        else:
            expected = next((v for v in votes if v), 0)
        assert CompositeOrdering([_Fixed(v) for v in votes]).compare(None, None) == expected


def test_lexicographic_cielab():
    keys = list(product((0.0, 0.5), (-0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)))
    for u, v in product(keys, keys):
        a = (u[0], u[1] ** 2 + u[2] ** 2, u[1], u[2])
        b = (v[0], v[1] ** 2 + v[2] ** 2, v[1], v[2])
        assert LexicoCIELAB().compare(u, v) == (a > b) - (a < b)


def test_bit_mixing_compares_the_interleaved_bits():
    def code(v):
        bits = [format(level, "08b") for level in v]
        return "".join(bits[c][i] for i in range(8) for c in range(3))

    levels = [(0, 0, 0), (255, 0, 0), (0, 255, 255), (1, 2, 3), (1, 2, 4), (128, 0, 0)]
    for u, v in product(levels, levels):
        a, b = code(u), code(v)
        got = BitMix().compare(np.array(u) / 255.0, np.array(v) / 255.0)
        assert got == (a > b) - (a < b)


def test_a_channel_count_is_the_identity_order():
    assert CustomLexico(3).compare([1, 0, 0], [0, 1, 1]) == 1
    assert CustomLexico(3).compare([0, 0, 1], [0, 1, 0]) == -1
