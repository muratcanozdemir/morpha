"""The Rust kernels (``morpha._native``) against the pure-Python code they
replace.

Each kernel must return exactly what the Python returns, so every case here
runs an algorithm twice -- with ``morpha._accel.native`` switched on and off --
and compares the full results: image type, dimensions and raw storage, or
every ``FlatSE``'s pixels, centre and ``BOX`` flag. The inputs cover all
four image types (including multi-channel ones, whose kernels read only the
first ``xdim * ydim`` entries), degenerate sizes, runs longer than 255
(``BPathOpening``'s byte wraparound), out-of-range ``area`` values, and
``ComputeSEs`` weights whose sums are not exact in binary.

Skipped when the extension isn't built (``MORPHA_PURE_PYTHON=1`` or a pure-Python install).
"""

from __future__ import annotations

import numpy as np
import pytest

from morpha import GlobalException, BooleanImage, ByteImage, DoubleImage, IntegerImage, _accel
from morpha.algorithms.hierarchy import (
    AlphaTree,
    MaxTree,
    MinTree,
    OmegaTree,
    TreeOfShapes,
    WatershedHierarchy,
)
from morpha.algorithms.mm.binary.attribute import BAreaClosing, BAreaOpening
from morpha.algorithms.mm.binary.path import BPathOpening
from morpha.algorithms.mm.gray.adaptive import ComputeSEs
from morpha.algorithms.mm.gray.connected import GAreaClosing, GAreaOpening
from morpha.algorithms.mm.gray.geo import FastGrayReconstruction
from morpha.algorithms.mm.gray.path import GPathOpening
from morpha.algorithms.mm.multi import MDilation, MErosion
from morpha.algorithms.segmentation import MeanShift, Watershed
from morpha.algorithms.shape import ConnectedComponents, GrayConnectedComponents
from morpha.algorithms.segmentation.MeanShift import _luv, _modes
from morpha.util.ordering import EuclideanNorm, Lexico, ReverseLexico
from morpha.util.se.FlatSE import FlatSE

NATIVE = _accel.native

pytestmark = pytest.mark.skipif(NATIVE is None, reason="morpha._native not built or disabled")

TYPES = [BooleanImage, ByteImage, IntegerImage, DoubleImage]


def make(cls, xdim, ydim, cdim, rng, density=0.5):
    img = cls(xdim, ydim, cdim)
    size = xdim * ydim * cdim
    fg = rng.random(size) < density
    if cls is BooleanImage:
        img._pixels[:] = fg
    elif cls is ByteImage:
        img._pixels[:] = np.where(fg, rng.integers(-127, 128, size), -128)
    elif cls is IntegerImage:
        img._pixels[:] = np.where(fg, rng.integers(-(2**31) + 1, 2**31, size), -(2**31))
    else:
        img._pixels[:] = np.where(fg, rng.uniform(1e-9, 1.0, size), rng.uniform(-1.0, 0.0, size))
    return img


def gray(xdim, ydim, rng, levels=256):
    img = ByteImage(xdim, ydim, 1)
    img.setByteArray(rng.integers(0, levels, xdim * ydim))
    return img


def lines(xdim, ydim, rng):
    """Long straight runs (longer than 255 on the long axis), so path
    lengths wrap in the ByteImage, plus diagonal and random noise."""
    img = BooleanImage(xdim, ydim, 1)
    a = np.zeros((ydim, xdim), bool)
    a[ydim // 2, :] = True
    a[:, xdim // 3] = True
    for i in range(min(xdim, ydim)):
        a[i, i] = True
    a |= rng.random((ydim, xdim)) < 0.2
    img._pixels[:] = a.ravel()
    return img


def run_both(monkeypatch, fn):
    native = fn()
    with monkeypatch.context() as m:
        m.setattr(_accel, "native", None)
        pure = fn()
    return native, pure


def assert_same_image(a, b):
    assert type(a) is type(b)
    assert (a.getXDim(), a.getYDim(), a.getCDim()) == (b.getXDim(), b.getYDim(), b.getCDim())
    assert a._pixels.dtype == b._pixels.dtype
    assert a._pixels.tobytes() == b._pixels.tobytes()


def assert_same(monkeypatch, fn):
    assert_same_image(*run_both(monkeypatch, fn))


SHAPES = [(1, 1), (1, 7), (7, 1), (2, 2), (5, 3), (17, 11), (40, 33)]


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize("cdim", [1, 3])
def test_bpathopening(monkeypatch, cls, cdim):
    rng = np.random.default_rng(1)
    for xdim, ydim in SHAPES:
        for density in (0.0, 0.3, 0.7, 1.0):
            img = make(cls, xdim, ydim, cdim, rng, density)
            for length in (0, 1, 3, 6, 300):
                a, b = run_both(monkeypatch, lambda: BPathOpening.invoke(img, length))
                assert_same_image(a, b)


def test_bpathopening_long_runs(monkeypatch):
    rng = np.random.default_rng(2)
    for xdim, ydim in [(300, 7), (7, 300), (280, 270)]:
        img = lines(xdim, ydim, rng)
        for length in (2, 50, 260):
            a, b = run_both(monkeypatch, lambda: BPathOpening.invoke(img, length))
            assert_same_image(a, b)


@pytest.mark.parametrize("alg", [BAreaOpening, BAreaClosing])
@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize("cdim", [1, 3])
def test_barea(monkeypatch, alg, cls, cdim):
    rng = np.random.default_rng(3)
    for xdim, ydim in SHAPES:
        for density in (0.0, 0.2, 0.45, 0.6, 1.0):
            img = make(cls, xdim, ydim, cdim, rng, density)
            for area in (-(2**70), -1, 0, 1, 2, 5, 40, xdim * ydim, xdim * ydim + 1, 2**70):
                a, b = run_both(monkeypatch, lambda: alg.invoke(img, area))
                assert_same_image(a, b)


def test_barea_non_int_area_falls_back(monkeypatch):
    # A float area isn't handed to the kernel (it takes an integer); the
    # Python path runs either way, so results agree trivially -- but it
    # must not raise.
    rng = np.random.default_rng(4)
    img = make(BooleanImage, 12, 9, 1, rng)
    a, b = run_both(monkeypatch, lambda: BAreaOpening.invoke(img, 3.5))
    assert_same_image(a, b)


def assert_same_ses(a, b):
    assert len(a) == len(b)
    for col_a, col_b in zip(a, b):
        assert len(col_a) == len(col_b)
        for sa, sb in zip(col_a, col_b):
            assert_same_image(sa, sb)
            assert (sa.center.x, sa.center.y) == (sb.center.x, sb.center.y)
            assert sa.BOX == sb.BOX


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 12])
def test_computeses(monkeypatch, size):
    rng = np.random.default_rng(10 + size)
    for xdim, ydim in [(1, 1), (1, 5), (6, 1), (5, 4), (13, 9)]:
        for levels in (2, 8, 256):
            img = gray(xdim, ydim, rng, levels)
            a, b = run_both(monkeypatch, lambda: ComputeSEs.invoke(img, size))
            assert_same_ses(a, b)


@pytest.mark.parametrize("weight", [0.0, 0.1, 1 / 3, 2.5])
def test_computeses_weights(monkeypatch, weight):
    # Costs that are not exact in binary must still be summed in the same order.
    img = gray(13, 9, np.random.default_rng(20), 8)
    for size in (1, 4, 11):
        a, b = run_both(monkeypatch, lambda: ComputeSEs.invoke(img, size, weight))
        assert_same_ses(a, b)


@pytest.mark.parametrize("cls", [BooleanImage, IntegerImage, DoubleImage])
def test_computeses_other_types(monkeypatch, cls):
    # getXYByte of Integer/Double images can lie far outside 0..255.
    rng = np.random.default_rng(30)
    img = make(cls, 9, 7, 1, rng, 0.6)
    if cls is DoubleImage:
        img._pixels[:] = rng.uniform(-3.0, 3.0, 63)
    for size in (2, 5, 9):
        a, b = run_both(monkeypatch, lambda: ComputeSEs.invoke(img, size))
        assert_same_ses(a, b)


def test_computeses_rejects_a_size_below_one(monkeypatch):
    img = gray(3, 3, np.random.default_rng(40))
    for size in (0, -3):
        with pytest.raises(GlobalException):
            ComputeSEs.invoke(img, size)
        with monkeypatch.context() as patch:
            patch.setattr(_accel, "native", None)
            with pytest.raises(GlobalException):
                ComputeSEs.invoke(img, size)


@pytest.mark.parametrize(
    "fn",
    [
        lambda img: GPathOpening.invoke(img, 4),
        lambda img: GAreaOpening.invoke(img, 6),
        lambda img: GAreaClosing.invoke(img, 6),
    ],
    ids=["GPathOpening", "GAreaOpening", "GAreaClosing"],
)
def test_gray_operators(monkeypatch, fn):
    rng = np.random.default_rng(50)
    for xdim, ydim in [(1, 1), (9, 7), (24, 19)]:
        img = gray(xdim, ydim, rng, 16)
        a, b = run_both(monkeypatch, lambda: fn(img))
        assert_same_image(a, b)


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize("area", [0, 2, 7, 10_000])
def test_gray_area_opening_and_closing(cls, area, monkeypatch):
    rng = np.random.default_rng(11)
    for shape in [(1, 1, 1), (1, 9, 1), (9, 7, 1), (6, 5, 3)]:
        img = make(cls, *shape, rng)
        if cls is DoubleImage:  # area filters take values in [0, 1]
            img.setDoubleArray(np.clip(img.getDoubleArray(), 0.0, 1.0))
        for operator in (GAreaOpening, GAreaClosing):
            assert_same(monkeypatch, lambda: operator.invoke(img, area))


@pytest.mark.parametrize("connectivity", [8])
def test_watershed(connectivity, monkeypatch):
    rng = np.random.default_rng(12)
    for shape in [(1, 1), (1, 9), (9, 1), (13, 11), (30, 30)]:
        for levels in (2, 5, 256):
            img = gray(*shape, rng, levels)
            assert_same(monkeypatch, lambda: Watershed.invoke(img))
    colour = make(ByteImage, 8, 7, 3, rng)
    assert_same(monkeypatch, lambda: Watershed.invoke(colour))


@pytest.mark.parametrize("ordering", [Lexico, ReverseLexico, EuclideanNorm])
@pytest.mark.parametrize("cls", TYPES)
def test_vector_dilation_and_erosion(ordering, cls, monkeypatch):
    rng = np.random.default_rng(13)
    cross = FlatSE.cross(3)
    for shape in [(1, 1, 3), (1, 6, 3), (7, 5, 3), (5, 4, 1)]:
        img = make(cls, *shape, rng)
        # Repeated and nearly equal vectors exercise the ties.
        if cls is DoubleImage:
            img._pixels[:] = np.round(img._pixels, 1) + rng.integers(0, 2, img.size()) * 1e-9
        for se in (FlatSE.square(3), FlatSE.square(9), cross):
            for operator in (MDilation, MErosion):
                assert_same(monkeypatch, lambda: operator.invoke(img, se, ordering()))


@pytest.mark.parametrize("spatial,band", [(0.5, 5.0), (2.5, 20.0), (8.0, 8.0), (1e9, 300.0)])
def test_mean_shift(monkeypatch, spatial, band):
    rng = np.random.default_rng(50)
    for xdim, ydim in [(1, 1), (1, 7), (9, 1), (17, 13)]:
        img = ByteImage(xdim, ydim, 3)
        img.setByteArray(rng.integers(0, 256, 3 * xdim * ydim) // 64 * 64 + 5)
        a, b = run_both(monkeypatch, lambda: MeanShift.invoke(img, spatial, band, 3))
        np.testing.assert_array_equal(a.getByteArray(), b.getByteArray())
        colors = _luv(img)
        a, b = run_both(monkeypatch, lambda: _modes(colors, xdim, ydim, spatial, band))
        for native, pure in zip(a, b):
            assert native.tobytes() == pure.tobytes()


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 9, 1), (9, 1, 1), (23, 17, 1), (8, 7, 3)])
def test_gray_reconstruction(monkeypatch, cls, inverse, connectivity, shape):
    rng = np.random.default_rng([11, inverse, connectivity, *shape])
    # Markers both below and above the mask, and masks with plateaus.
    marker = make(cls, *shape, rng)
    mask = make(cls, *shape, rng, density=0.8)
    native, pure = run_both(
        monkeypatch,
        lambda: FastGrayReconstruction.invoke(marker, mask, connectivity, inverse),
    )
    assert_same_image(native, pure)


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (23, 17), (40, 40)])
@pytest.mark.parametrize("cls", TYPES)
def test_connected_components(monkeypatch, cls, connectivity, shape):
    rng = np.random.default_rng([12, connectivity, *shape])
    image = make(cls, *shape, 1, rng, density=0.6)
    native, pure = run_both(monkeypatch, lambda: ConnectedComponents.invoke(image, connectivity))
    assert native == pure  # the same components, with their pixels in the same order
    zones = gray(*shape, rng, levels=3)
    native, pure = run_both(
        monkeypatch, lambda: GrayConnectedComponents.invoke(zones, connectivity)
    )
    assert native == pure


@pytest.mark.parametrize("inverse", [False, True])
def test_gray_reconstruction_ties_and_mixed_types(monkeypatch, inverse):
    rng = np.random.default_rng([13, inverse])
    values = np.array([-np.inf, -0.0, 0.0, 0.5, 1.5, np.inf])
    marker, mask = DoubleImage(19, 13, 1), DoubleImage(19, 13, 1)
    marker.setDoubleArray(rng.choice(values, 19 * 13))
    mask.setDoubleArray(rng.choice(values, 19 * 13))
    for first, second in [(marker, mask), (gray(19, 13, rng), mask)]:
        native, pure = run_both(
            monkeypatch, lambda: FastGrayReconstruction.invoke(first, second, 8, inverse)
        )
        assert_same_image(native, pure)


@pytest.mark.parametrize(
    "algorithm", [MaxTree, MinTree, AlphaTree, OmegaTree, TreeOfShapes, WatershedHierarchy]
)
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (2, 2), (23, 17), (40, 40)])
def test_component_trees(monkeypatch, shape, algorithm):
    rng = np.random.default_rng([14, *shape])
    for pixels in (
        rng.integers(0, 4, shape).astype(np.uint8),  # many ties
        rng.integers(0, 256, shape).astype(np.uint8),
        rng.choice([-1.5, -0.0, 0.0, 0.25, 1e300], shape),
        rng.random(shape),
    ):
        native, pure = run_both(monkeypatch, lambda: algorithm.invoke(pixels))
        assert native.parent.tobytes() == pure.parent.tobytes()
        assert native.altitude.tobytes() == pure.altitude.tobytes()


@pytest.mark.parametrize(
    "spatial,band", [(1.0, 3.0), (2.0, 6.0), (3.5, 12.0), (6.0, 4.0), (1e3, 3.0), (1e3, 9.0)]
)
def test_mean_shift_climbs_of_many_steps(spatial, band):
    # Gentle slopes, where the mode drifts for many steps and the stopping rule tells.
    rng = np.random.default_rng(51)
    for xdim, ydim in [(23, 4), (4, 23), (16, 15)]:
        y, x = np.divmod(np.arange(xdim * ydim), xdim)
        colors = np.stack([x * 1.7, y * 1.3, (x + y) * 0.6], axis=1)
        # ``flat`` moves the position alone; whole colour steps put pixels right on the band.
        for flat, noise in ((1, 0.0), (1, 0.05), (1, 1.0), (0, 0.0), (0, 0.01)):
            noisy = flat * colors + noise * rng.random(colors.shape)
            a = _modes(noisy, xdim, ydim, spatial, band)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(_accel, "native", None)
                b = _modes(noisy, xdim, ydim, spatial, band)
            for native, pure in zip(a, b):
                assert native.tobytes() == pure.tobytes()

    steps = np.repeat(np.arange(23.0) % 7 * 3, 3).reshape(-1, 3) * [1, 0, 0]
    a = _modes(steps, 23, 1, spatial, 3.0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_accel, "native", None)
        b = _modes(steps, 23, 1, spatial, 3.0)
    for native, pure in zip(a, b):
        assert native.tobytes() == pure.tobytes()


def test_tree_of_shapes_of_many_small_images(monkeypatch):
    rng = np.random.default_rng(52)
    for _ in range(300):
        xdim, ydim = rng.integers(1, 7, 2).tolist()
        img = gray(xdim, ydim, rng, int(rng.integers(2, 6)))
        a, b = run_both(monkeypatch, lambda: TreeOfShapes.invoke(img))
        np.testing.assert_array_equal(a.parent, b.parent)
        np.testing.assert_array_equal(a.altitude, b.altitude)


@pytest.mark.parametrize(
    "call",
    [
        lambda n, short: n.amoeba_masks(short, 2, 2, 1, 1.0),
        lambda n, short: n.gray_reconstruction(short, bytes(32), 2, 2, 8, False),
        lambda n, short: n.gray_area_opening(bytes(7), 2, 2, 1),
        lambda n, short: n.mean_shift_modes(bytes(88), 2, 2, 1.0, 1.0),
        lambda n, short: n.vector_extremum(short, 2, 2, 1, [(0, 0)], 0, True),
        lambda n, short: n.watershed_channel(bytes(3), 2, 2, 8),
        lambda n, short: n.binary_tree(2, np.array([2], "<i8").tobytes(), bytes(8)),
        lambda n, short: n.binary_tree(2**62, b"", b""),
        lambda n, short: n.tree_of_shapes(b"", b"", 0, 1, b"", b""),
    ],
    ids=["amoeba", "reconstruction", "area", "meanshift", "vector", "watershed", "index",
         "too_many_leaves", "empty_grid"],
)  # fmt: skip
def test_the_kernels_refuse_buffers_that_do_not_fit(call):
    with pytest.raises(ValueError):
        call(NATIVE, bytes(31))
