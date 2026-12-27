"""Regressions at the edges: edited elements, thin images and rounding boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from _images import byte_image, mask_image

from morpha import BooleanImage
from morpha.algorithms.conversion.RGB2NUHSY733 import RGB2NUHSY733
from morpha.algorithms.mm.gray import GDilation
from morpha.algorithms.plants.PetioleRemoval import PetioleRemoval
from morpha.algorithms.statistical import ZernikeMoment
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.NonFlatSE import NonFlatSE
from morpha.util.Tools import Tools


def dot() -> np.ndarray:
    values = np.zeros((5, 5), dtype=np.uint8)
    values[2, 2] = 200
    return values


@pytest.mark.parametrize("used", [False, True])
def test_an_edited_element_is_applied_as_it_now_is(used):
    se = FlatSE.square(3)
    if used:
        GDilation.invoke(dot(), se)
    se.setXYBoolean(0, 0, False)
    assert not se.BOX
    want = np.zeros((5, 5), dtype=np.uint8)
    want[1:4, 1:4] = 200
    want[1, 1] = 0
    assert np.array_equal(GDilation.invoke(dot(), se), want)
    se.setXYBoolean(0, 0, True)
    assert se.BOX
    assert len(se.getCoords()) == 9


def test_cached_offsets_follow_the_centre_and_the_nan_weights():
    se = FlatSE.cross(3)
    assert (0, 0) in {(p.x, p.y) for p in se.getCoords()}
    se.center = type(se.center)(0, 0)
    assert {(p.x, p.y) for p in se.getCoords()} == {(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)}
    kernel = NonFlatSE.box(3, 1, 1.0)
    assert len(kernel.getCoords()) == 3
    kernel.setXYDouble(0, 0, np.nan)
    assert len(kernel.getCoords()) == 2


@pytest.mark.parametrize("shape", [(1, 5), (5, 1), (1, 1)])
def test_zernike_moments_of_a_one_pixel_wide_image(shape):
    assert ZernikeMoment.invoke(byte_image(np.full(shape, 200)), 0, 0) == pytest.approx(1.0)


def test_non_uniform_hsy_levels_are_exact_at_their_boundaries():
    # Every saturation the bytes can make, at each low value of the other channels.
    high, low = np.tril_indices(256)
    rgb = np.stack([high, low, low], axis=1).reshape(1, -1, 3).astype(np.uint8)
    got = RGB2NUHSY733.invoke(byte_image(rgb)).getByteArray().reshape(-1, 3)
    assert np.array_equal(got[:, 1], (high - low) // 86)
    assert np.array_equal(got[:, 2], (299 * high + 701 * low) // 86000)


def test_stalk_removal_gives_a_mask_with_or_without_a_stalk():
    square = np.zeros((10, 10), dtype=np.uint8)
    square[2:8, 2:8] = 255
    result = PetioleRemoval.invoke(byte_image(square))
    assert isinstance(result, BooleanImage)
    assert np.array_equal(result.to_numpy(), square > 0)


def test_different_pixels_are_counted_over_all_channels():
    a = np.zeros((2, 3, 3), dtype=np.uint8)
    b = a.copy()
    b[1, 2, 2] = 9
    b[0, 0] = 9
    assert Tools.numberOfDifferentPixels(byte_image(a), byte_image(b)) == 2
    assert Tools.numberOfDifferentPixels(mask_image(np.eye(2)), mask_image(np.eye(2))) == 0
