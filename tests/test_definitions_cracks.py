"""``CrackRemoval`` against a pixel-by-pixel version of its definition."""

from __future__ import annotations

import numpy as np
import pytest

from morpha import GlobalException, IntegerImage
from morpha.algorithms.restoration import CrackRemoval
from morpha.util.se import FlatSE


def by_definition(pixels, mask, se):
    ydim, xdim = pixels.shape[:2]
    values = pixels.reshape(ydim, xdim, -1).copy()
    unknown = {(y, x) for y, x in np.argwhere(mask).tolist()}
    while unknown:
        found = {}
        for y, x in unknown:
            near = [
                values[y + p.y, x + p.x]
                for p in se.getCoords()
                if 0 <= y + p.y < ydim and 0 <= x + p.x < xdim and (y + p.y, x + p.x) not in unknown
            ]
            if near:
                found[y, x] = np.sort(np.array(near), axis=0)[len(near) // 2]
        if not found:
            break
        for at, value in found.items():
            values[at] = value
        unknown -= found.keys()
    return values.reshape(pixels.shape)


@pytest.mark.parametrize("shape", [(12, 15), (12, 15, 3), (1, 9)])
@pytest.mark.parametrize("size", [3, 5])
@pytest.mark.parametrize("share", [0.2, 0.9])
def test_random_images(shape, size, share):
    rng = np.random.default_rng(size)
    pixels = rng.integers(0, 256, shape).astype(np.uint8)
    mask = rng.random(shape[:2]) < share
    se = FlatSE.square(size)
    got = CrackRemoval.invoke(pixels, mask, se)
    np.testing.assert_array_equal(got, by_definition(pixels, mask, se))


def test_a_marked_line_is_filled_and_the_inputs_are_left_alone():
    pixels = np.full((9, 9), 200, np.uint8)
    pixels[:, 4] = 20
    mask = (pixels == 20).astype(np.uint8)
    got = CrackRemoval.invoke(pixels, mask, FlatSE.square(3))
    np.testing.assert_array_equal(got, np.full((9, 9), 200))
    assert pixels[0, 4] == 20
    assert mask.sum() == 9


def test_a_crack_wider_than_the_element_is_filled_from_its_edges():
    pixels = np.full((15, 15), 200, np.uint8)
    pixels[:, 5:10] = 20
    got = CrackRemoval.invoke(pixels, pixels == 20, FlatSE.square(3))
    np.testing.assert_array_equal(got, np.full((15, 15), 200))


@pytest.mark.parametrize("marked", [False, True])
def test_with_nothing_marked_or_nothing_to_fill_from_the_image_is_kept(marked):
    pixels = np.arange(20, dtype=np.uint8).reshape(4, 5)
    got = CrackRemoval.invoke(pixels, np.full((4, 5), marked), FlatSE.square(3))
    np.testing.assert_array_equal(got, pixels)


def test_integer_pixels_outside_the_mask_are_exact():
    values = np.array([np.iinfo(np.int32).min, -1, 7, np.iinfo(np.int32).max])
    image = IntegerImage(4, 1, 1)
    image.setIntArray(values)
    got = CrackRemoval.invoke(image, np.array([[False, False, True, False]]), FlatSE.square(3))
    np.testing.assert_array_equal(got.ravel(), [values[0], -1, values[3], values[3]])


@pytest.mark.parametrize("shape", [(4, 6), (5, 5), (4, 5, 3)])
def test_a_mask_of_another_size_or_with_several_channels_is_refused(shape):
    with pytest.raises(GlobalException, match="mask"):
        CrackRemoval.invoke(np.zeros((4, 5), np.uint8), np.zeros(shape, bool), FlatSE.square(3))
