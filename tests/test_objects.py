"""Structuring elements and vector orderings that the caller builds."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from morpha import BooleanImage, ByteImage, GlobalException, Point, _accel
from morpha.algorithms.mm.binary.BDilation import BDilation
from morpha.algorithms.mm.binary.BErosion import BErosion
from morpha.algorithms.mm.multi.MErosion import MErosion
from morpha.util.ordering import (
    BitMix,
    CompositeOrdering,
    CustomLexico,
    Lexico,
    LexicoCIELAB,
    SpectralAngular,
)
from morpha.util.se import FlatSE

CENTRES = [(-1, 1), (3, 0), (1, 3), (1, -1), (3, 3), (-4, -4), (40, 2)]


def pixels() -> np.ndarray:
    return np.random.default_rng(3).random((7, 9)) < 0.5


@pytest.mark.parametrize("centre", CENTRES)
def test_centre_outside_the_element(centre):
    cx, cy = centre
    se = FlatSE.square(3, cx, cy)
    offsets = [(x - cx, y - cy) for x in range(3) for y in range(3)]
    assert sorted((p.x, p.y) for p in se.getCoords()) == sorted(offsets)

    image = pixels()
    height, width = image.shape
    for algorithm, sign, pick in ((BDilation, -1, any), (BErosion, 1, all)):
        expected = image.copy()  # a pixel that no sample reaches keeps its value
        for y in range(height):
            for x in range(width):
                samples = [
                    image[y + sign * dy, x + sign * dx]
                    for dx, dy in offsets
                    if 0 <= x + sign * dx < width and 0 <= y + sign * dy < height
                ]
                if samples:
                    expected[y, x] = pick(samples)
        assert np.array_equal(algorithm.invoke(image, se), expected)


def test_centre_outside_an_element_with_no_pixel_at_the_wrapped_index():
    se = FlatSE(2, 2, Point(2, 0))  # flat index 2 is the pixel (0, 1)
    se.setXYBoolean(0, 1, True)
    assert [(p.x, p.y) for p in se.getCoords()] == [(-2, 1)]
    image = BooleanImage(4, 4)
    image.fillBoolean(True)
    assert BErosion.invoke(image, se).to_numpy().all()


@pytest.mark.parametrize(
    ("ordering", "channels"),
    [
        (BitMix(), 1),
        (BitMix(), 4),
        (LexicoCIELAB(), 1),
        (LexicoCIELAB(), 4),
        (CustomLexico(3), 1),
        (CustomLexico(3), 4),
        (CustomLexico([1, 0]), 3),
        (SpectralAngular(), 2),
    ],
)
def test_ordering_on_the_wrong_number_of_channels(ordering, channels):
    image = ByteImage(5, 4, channels)  # constant, so every comparison is a tie
    with pytest.raises(GlobalException, match="channels"):
        MErosion.invoke(image, FlatSE.square(3), ordering)


@pytest.mark.parametrize("order", [[0, 0], [1, 2], [0, 2, 3]])
def test_custom_lexico_takes_a_permutation(order):
    with pytest.raises(GlobalException, match="channelOrder"):
        CustomLexico(order)


@pytest.mark.parametrize("count", [2, 4])
def test_composite_ordering_takes_three(count):
    with pytest.raises(GlobalException, match="three"):
        CompositeOrdering([Lexico()] * count)


# The address space is capped just above what the masks take, so that the kernel can
# compute them but Python cannot copy them.
_CAPPED = """
import resource
from morpha import _accel
used = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
size, pixels = 2000, 9
masks = pixels * (2 * size + 1) ** 2
resource.setrlimit(resource.RLIMIT_AS, (used + masks * 3 // 2, resource.RLIM_INFINITY))
try:
    _accel.native.amoeba_masks(bytes(8 * pixels), 3, 3, size, 0.25)
except MemoryError:
    print("MemoryError")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc and RLIMIT_AS")
@pytest.mark.skipif(_accel.native is None, reason="needs the Rust extension")
def test_a_result_too_large_to_return_is_a_memory_error():
    run = subprocess.run([sys.executable, "-c", _CAPPED], capture_output=True, text=True)
    assert run.stdout.strip() == "MemoryError", run.stderr[-2000:]
