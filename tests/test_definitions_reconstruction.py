"""Reconstructions and fill holes on every kind of image, and structuring elements that do not
contain their centre.
"""

from __future__ import annotations

import numpy as np
import pytest
from _images import bools, double_image, mask_image

from morpha import BooleanImage, ByteImage, DoubleImage, IntegerImage, Point, from_numpy
from morpha.algorithms.mm import binary, gray, multi
from morpha.algorithms.mm.binary import geo as bgeo
from morpha.algorithms.mm.gray import geo as ggeo
from morpha.algorithms.mm.multi import geo as mgeo
from morpha.util.ordering import Lexico
from morpha.util.se.FlatSE import FlatSE

RNG = np.random.default_rng(7)
SQUARE = FlatSE.square(3)

# Values that a round trip through 256 grey levels would change.
VALUES = {
    "double": RNG.random((9, 11)),
    "outside [0, 1]": RNG.random((9, 11)) * 6.0 - 3.0,
    "int32": RNG.integers(-1000, 1000, (9, 11)).astype(np.int32),
    "uint8": RNG.integers(0, 256, (9, 11)).astype(np.uint8),
}


def element(rows, center) -> FlatSE:
    mask = np.array(rows, dtype=bool)
    se = FlatSE(mask.shape[1], mask.shape[0], Point(*center))
    se.setBooleanArray(mask.reshape(-1))
    return se


ELEMENTS = {
    "square": SQUARE,
    "corner": FlatSE.square(3, 0, 0),
    "beside": element([[0, 0, 1]], (0, 0)),
    "far": element([[0, 0, 0, 0, 1]], (0, 0)),
    "angle": element([[1, 1], [1, 0]], (1, 1)),
}


def lower(values: np.ndarray) -> np.ndarray:
    """A marker below ``values`` that keeps their dtype."""
    return np.minimum(values, np.roll(values, 3))


def dilate(a: np.ndarray) -> np.ndarray:
    padded = np.pad(a, 1, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).max((2, 3))


def reconstruction(marker: np.ndarray, mask: np.ndarray) -> np.ndarray:
    current = np.minimum(marker, mask)
    while True:
        following = np.minimum(dilate(current), mask)
        if np.array_equal(following, current):
            return current
        current = following


def inverted(a: np.ndarray) -> np.ndarray:
    """An order-reversing involution for every dtype here."""
    return ~a if a.dtype.kind in "iu" else -a


@pytest.mark.parametrize("name", VALUES)
def test_reconstructions_keep_the_values(name):
    mask = VALUES[name]
    marker = lower(mask)
    expected = reconstruction(marker, mask)
    np.testing.assert_array_equal(
        ggeo.FastGrayReconstruction.invoke(marker, mask, 8, False), expected
    )
    np.testing.assert_array_equal(
        ggeo.FastGrayReconstruction.invoke(inverted(marker), inverted(mask), 8, True),
        inverted(expected),
    )
    np.testing.assert_array_equal(ggeo.FastGrayReconstruction.invoke(mask, mask, 8, False), mask)


@pytest.mark.parametrize("name", VALUES)
def test_opening_and_closing_by_reconstruction_keep_the_values(name):
    f = VALUES[name]
    np.testing.assert_array_equal(
        ggeo.GOpeningByReconstruction.invoke(f, SQUARE),
        reconstruction(gray.GErosion.invoke(f, SQUARE), f),
    )
    np.testing.assert_array_equal(
        ggeo.GClosingByReconstruction.invoke(f, SQUARE),
        inverted(reconstruction(inverted(gray.GDilation.invoke(f, SQUARE)), inverted(f))),
    )


@pytest.mark.parametrize("name", VALUES)
def test_fill_holes_keeps_the_values(name):
    f = VALUES[name]
    filled = ggeo.GFillHole.invoke(f)
    assert filled.dtype == f.dtype
    assert (filled >= f).all()
    for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
        np.testing.assert_array_equal(filled[edge], f[edge])
    np.testing.assert_array_equal(ggeo.GFillHole.invoke(filled), filled)

    pit = f.copy()
    pit[3:6, 3:6] = f.max()
    pit[4, 4] = f.min()
    assert ggeo.GFillHole.invoke(pit)[4, 4] == f.max()


def ring(value, kind):
    pixels = np.zeros((7, 7), np.uint8)
    pixels[1:6, 1:6] = value
    pixels[2:5, 2:5] = 0
    image = kind(7, 7)
    image.setByteArray(pixels.reshape(-1))
    return image


@pytest.mark.parametrize("value", [1, 100, 200, 255])
@pytest.mark.parametrize("kind", [ByteImage, DoubleImage, IntegerImage, BooleanImage])
def test_binary_fill_hole_and_clear_border_take_any_foreground_value(kind, value):
    image = ring(value, kind)
    foreground = image.getBooleanArray().reshape(7, 7)
    if kind is IntegerImage:
        # A byte 0 is not the smallest int32, so say what is background.
        image.setBooleanArray(ring(value, ByteImage).getBooleanArray())
        foreground = image.getBooleanArray().reshape(7, 7)
    square = np.zeros((7, 7), bool)
    square[1:6, 1:6] = True

    filled = bgeo.BFillHole.invoke(image)
    assert type(filled) is kind
    np.testing.assert_array_equal(bools(filled), square)

    cleared = bgeo.BClearBorderObjects.invoke(image)
    assert type(cleared) is kind
    np.testing.assert_array_equal(bools(cleared), foreground)


def test_binary_geodesic_operators_read_grey_masks_as_binary():
    grey = from_numpy(np.where(RNG.random((9, 11)) > 0.4, 90, 0).astype(np.uint8))
    for result in (
        bgeo.BGeodesicDilation.invoke(grey, SQUARE, grey),
        bgeo.BGeodesicErosion.invoke(grey, SQUARE, grey),
        bgeo.BReconstructionByDilation.invoke(grey, SQUARE, grey),
        bgeo.BReconstructionByErosion.invoke(grey, SQUARE, grey),
        bgeo.BOpeningByReconstruction.invoke(grey, SQUARE),
        bgeo.BClosingByReconstruction.invoke(grey, SQUARE),
    ):
        assert set(np.unique(result.getByteArray())) <= {0, 255}


M = RNG.random((6, 9)) > 0.5


@pytest.mark.parametrize("shape", [(6, 9), (1, 1), (2, 3)])
@pytest.mark.parametrize("name", ELEMENTS)
@pytest.mark.parametrize(
    "op",
    ["Dilation", "Erosion", "Opening", "Closing", "Gradient", "TopHat", "BotHat"],
)
def test_binary_and_gray_agree_for_any_element(op, name, shape):
    se, m = ELEMENTS[name], M[: shape[0], : shape[1]]
    pixels = np.where(m, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(
        getattr(binary, "B" + op).invoke(mask_image(m), se).getByteArray(),
        getattr(gray, "G" + op).invoke(pixels, se).reshape(-1),
    )


@pytest.mark.parametrize("name", ELEMENTS)
@pytest.mark.parametrize("op", ["OpeningByReconstruction", "ClosingByReconstruction"])
def test_the_families_agree_on_reconstructions(op, name):
    se = ELEMENTS[name]
    f = VALUES["uint8"]
    expected = getattr(ggeo, "G" + op).invoke(f, se)
    for cls in (getattr(mgeo, "M" + op), getattr(mgeo, f"M{op}Classic")):
        np.testing.assert_array_equal(cls.invoke(f, se, Lexico()), expected)
    pixels = np.where(M, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(
        getattr(bgeo, "B" + op).invoke(pixels, se), getattr(ggeo, "G" + op).invoke(pixels, se)
    )


@pytest.mark.parametrize("name", ELEMENTS)
def test_iterated_and_fast_reconstructions_agree_for_a_marker_above_the_mask(name):
    f, g = VALUES["uint8"], np.roll(VALUES["uint8"], 17)
    for dilation, inverse in (("Dilation", False), ("Erosion", True)):
        expected = ggeo.FastGrayReconstruction.invoke(g, f, 8, inverse)
        for result in (
            getattr(ggeo, "GReconstructionBy" + dilation).invoke(g, ELEMENTS["square"], f),
            getattr(mgeo, "MReconstructionBy" + dilation).invoke(g, SQUARE, f, Lexico()),
        ):
            np.testing.assert_array_equal(result, expected)
    dilated = multi.MDilation.invoke(g, ELEMENTS[name], Lexico())
    np.testing.assert_array_equal(dilated, gray.GDilation.invoke(g, ELEMENTS[name]))


def test_reconstruction_rejects_nan():
    f = double_image(VALUES["double"])
    g = double_image(np.full((9, 11), np.nan))
    for marker, mask in ((f, g), (g, f)):
        with pytest.raises(Exception, match="NaN"):
            ggeo.FastGrayReconstruction.invoke(marker, mask, 8, False)
