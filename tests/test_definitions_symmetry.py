"""Symmetric structuring elements, and the operators that should commute with mirroring."""

from __future__ import annotations

import numpy as np
import pytest

from morpha.algorithms.mm import gray
from morpha.algorithms.mm.gray import floating
from morpha.algorithms.statistical import ZernikeMoment
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE
from morpha.util.se.NonFlatSE import NonFlatSE

F = np.random.default_rng(11).random((12, 15))

MIRRORS = {
    "left-right": lambda a: a[:, ::-1],
    "up-down": lambda a: a[::-1],
    "transpose": lambda a: a.T,
}


def symmetric(a: np.ndarray) -> bool:
    return all(
        np.array_equal(mirror(a), a, equal_nan=a.dtype.kind == "f") for mirror in MIRRORS.values()
    )


@pytest.mark.parametrize("radius", range(1, 41))
@pytest.mark.parametrize("shape", ["circle", "centerlessCircle", "disk"])
def test_round_elements_are_symmetric(shape, radius):
    assert symmetric(getattr(FlatSE, shape)(radius).to_numpy())


@pytest.mark.parametrize("radius", range(1, 13))
def test_cylinders_are_symmetric(radius):
    assert symmetric(NonFlatSE.cylinder(radius, 0.5).to_numpy())


@pytest.mark.parametrize("mirror", MIRRORS)
@pytest.mark.parametrize("op", ["Erosion", "Dilation", "Opening", "Closing"])
def test_circle_morphology_commutes_with_mirroring(op, mirror):
    flip, se = MIRRORS[mirror], FlatSE.circle(3)
    operator = getattr(gray, "G" + op)
    np.testing.assert_array_equal(operator.invoke(flip(F).copy(), se), flip(operator.invoke(F, se)))


@pytest.mark.parametrize("mirror", MIRRORS)
@pytest.mark.parametrize("op", ["Erosion", "Dilation", "Opening", "Closing"])
def test_floating_morphology_commutes_with_mirroring(op, mirror):
    flip, se = MIRRORS[mirror], FloatingFlatSE.circle(2, 16)
    operator = getattr(floating, "GFloating" + op)
    np.testing.assert_allclose(
        operator.invoke(flip(F).copy(), se), flip(operator.invoke(F, se)), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("shape", [(8, 8), (9, 9), (12, 12), (2, 2)])
@pytest.mark.parametrize("n, m", [(0, 0), (2, 0), (3, 1), (4, 2), (5, 5)])
def test_zernike_moments_ignore_mirroring_and_quarter_turns(shape, n, m):
    pixels = F[: shape[0], : shape[1]]
    expected = ZernikeMoment.invoke(pixels.copy(), n, m)
    for turned in (np.rot90(pixels), pixels[:, ::-1], pixels[::-1], pixels.T):
        assert ZernikeMoment.invoke(turned.copy(), n, m) == pytest.approx(expected, abs=1e-12)


def test_the_zernike_disc_reaches_the_corners():
    for size in range(2, 40):
        corners = np.zeros((size, size))
        corners[0, 0] = corners[0, -1] = corners[-1, 0] = corners[-1, -1] = 1.0
        # The moment of order (0, 0) is the share of the intensity inside the disc.
        assert ZernikeMoment.invoke(corners, 0, 0) == pytest.approx(1.0), size
