"""Iterative operators end, and end where their definitions say."""

from __future__ import annotations

import numpy as np
import pytest
from _images import byte_image, double_image, mask_image

from morpha import GlobalException, IntegerImage
from morpha.algorithms.arithmetic import Equal
from morpha.algorithms.mm.binary.geo.BReconstructionByDilation import BReconstructionByDilation
from morpha.algorithms.mm.binary.geo.BReconstructionByErosion import BReconstructionByErosion
from morpha.algorithms.mm.gray import GMedianImage
from morpha.algorithms.mm.gray.geo.GReconstructionByDilation import GReconstructionByDilation
from morpha.algorithms.mm.gray.geo.GReconstructionByErosion import GReconstructionByErosion
from morpha.algorithms.mm.multi.geo.MReconstructionByDilation import MReconstructionByDilation
from morpha.algorithms.mm.multi.geo.MReconstructionByErosion import MReconstructionByErosion
from morpha.algorithms.mm.multi.MLambdaLeveling import MLambdaLeveling
from morpha.util.ordering import CompositeOrdering, CustomLexico, Lexico
from morpha.util.se.FlatSE import FlatSE

RNG = np.random.default_rng(16)
RING = FlatSE.hollowSquare(3)


def integers(values) -> IntegerImage:
    values = np.asarray(values)
    img = IntegerImage(values.shape[1], values.shape[0], 1)
    img.setIntArray(values.reshape(-1))
    return img


def under_the_ring(marker: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Dilate by the eight neighbours under ``mask``, keeping what is there, until stable."""
    out = np.minimum(marker, mask)
    while True:
        padded = np.pad(out, 1, constant_values=out.min())
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        step = np.maximum(out, np.minimum(windows.max(axis=(2, 3)), mask))
        if np.array_equal(step, out):
            return out
        out = step


@pytest.mark.parametrize("seed", range(5))
def test_reconstructions_end_for_an_element_without_its_centre(seed):
    rng = np.random.default_rng(seed)
    marker, mask = rng.integers(0, 256, (2, 6, 7))
    got = GReconstructionByDilation.invoke(byte_image(marker), RING, byte_image(mask))
    assert np.array_equal(got.to_numpy(), under_the_ring(marker, mask))
    dual = GReconstructionByErosion.invoke(byte_image(255 - marker), RING, byte_image(255 - mask))
    assert np.array_equal(dual.to_numpy(), 255 - under_the_ring(marker, mask))


def test_binary_and_vector_reconstructions_end_for_an_element_without_its_centre():
    marker, mask = RNG.integers(0, 2, (2, 6, 7)).astype(bool)
    want = under_the_ring(marker.astype(int), mask.astype(int)).astype(bool)
    got = BReconstructionByDilation.invoke(mask_image(marker), RING, mask_image(mask))
    assert np.array_equal(got.to_numpy(), want)
    dual = BReconstructionByErosion.invoke(mask_image(~marker), RING, mask_image(~mask))
    assert np.array_equal(dual.to_numpy(), ~want)

    # With three equal channels, the lexicographic order is the order of grey levels.
    grey_marker, grey_mask = RNG.integers(0, 256, (2, 6, 7))
    colour = [byte_image(np.dstack([g] * 3)) for g in (grey_marker, grey_mask)]
    got = MReconstructionByDilation.invoke(colour[0], RING, colour[1], Lexico())
    assert np.array_equal(got.to_numpy()[:, :, 0], under_the_ring(grey_marker, grey_mask))
    colour = [byte_image(np.dstack([255 - g] * 3)) for g in (grey_marker, grey_mask)]
    dual = MReconstructionByErosion.invoke(colour[0], RING, colour[1], Lexico())
    assert np.array_equal(dual.to_numpy()[:, :, 0], 255 - under_the_ring(grey_marker, grey_mask))


def intransitive() -> CompositeOrdering:
    return CompositeOrdering([CustomLexico([0, 1, 2]), CustomLexico([1, 2, 0]),
                              CustomLexico([2, 0, 1])])  # fmt: skip


def raises_or_returns(operator) -> bool:
    try:
        operator()
    except GlobalException as error:
        assert "not transitive" in str(error)
        return True
    return False


# Images on which the majority vote goes round, found by trying seeds in turn.
@pytest.mark.parametrize("name,seed", [("dilation", 242), ("erosion", 116)])
def test_a_reconstruction_that_cycles_raises(name, seed):
    a, b = (np.random.default_rng(seed).integers(0, 4, (2, 5, 5, 3)) * 60).astype(np.uint8)
    operator = {"dilation": MReconstructionByDilation, "erosion": MReconstructionByErosion}[name]
    with pytest.raises(GlobalException, match="not transitive"):
        operator.invoke(byte_image(a), FlatSE.square(3), byte_image(b), intransitive())


def test_a_leveling_that_cycles_raises():
    cycles = 0
    for seed in range(20):
        a, b = (np.random.default_rng(seed).integers(0, 4, (2, 5, 5, 3)) * 60).astype(np.uint8)
        try:
            MLambdaLeveling.invoke(
                byte_image(a), byte_image(b), FlatSE.square(3), intransitive(), 3
            )
        except GlobalException as error:
            assert "not transitive" in str(error)
            cycles += 1
    assert 0 < cycles < 20


def test_integer_levels_one_apart_are_not_equal():
    assert not Equal.invoke(integers([[1, 2]]), integers([[3, 40]]))
    assert Equal.invoke(integers([[1, 2]]), integers([[1, 2]]))


def test_reconstruction_of_small_integer_levels_runs_to_the_end():
    marker = integers([[30, 0, 0, 0, 0, 0]])
    mask = integers([[30] * 6])
    got = GReconstructionByDilation.invoke(marker, FlatSE.square(3), mask)
    assert np.array_equal(got.to_numpy(), mask.to_numpy())
    median = GMedianImage.invoke(marker, mask)
    assert np.array_equal(median.to_numpy(), mask.to_numpy())


@pytest.mark.parametrize("operator", [GReconstructionByDilation, GReconstructionByErosion])
def test_gray_reconstructions_reject_nan(operator):
    nan = double_image(np.array([[np.nan, 0.5]]))
    one = double_image(np.array([[1.0, 1.0]]))
    for marker, mask in ((nan, one), (one, nan)):
        with pytest.raises(GlobalException):
            operator.invoke(marker, FlatSE.square(3), mask)
