"""Unit checks for the libm-backed array helpers in ``morpha._numerics``."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from morpha._numerics import (
    det_acos,
    det_acos_arr,
    det_atan2,
    det_atan2_arr,
    det_cos,
    det_cos_arr,
    det_exp,
    det_exp_arr,
    det_log10,
    det_log10_arr,
    det_pow,
    det_pow_arr,
    det_sin,
    det_sin_arr,
)

EDGE = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    1e-300,
    -1e-300,
    5e-324,
    math.pi,
    -math.pi,
    1e6,
    -1e6,
    1e22,
    709.0,
    710.0,
    -745.0,
    -1000.0,
    math.inf,
    -math.inf,
    math.nan,
]


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def same(a: float, b: float) -> bool:
    if a != a and b != b:
        return True
    return bits(a) == bits(b)


@pytest.mark.parametrize(
    "scalar, arr",
    [
        (det_sin, det_sin_arr),
        (det_cos, det_cos_arr),
        (det_exp, det_exp_arr),
        (det_log10, det_log10_arr),
        (det_acos, det_acos_arr),
    ],
)
def test_unary_arr_matches_scalar(scalar, arr):
    xs = np.array(EDGE + list(np.linspace(-50.0, 50.0, 1001)))
    out = arr(xs)
    assert out.dtype == np.float64 and out.shape == xs.shape
    for x, got in zip(xs, out):
        assert same(float(got), scalar(float(x))), (scalar.__name__, x)


def test_atan2_arr_matches_scalar():
    ys, xs = np.meshgrid(np.array(EDGE), np.array(EDGE))
    out = det_atan2_arr(ys, xs)
    for y, x, got in zip(ys.ravel(), xs.ravel(), out.ravel()):
        assert same(float(got), det_atan2(float(y), float(x)))


def test_pow_arr_matches_scalar_2d():
    base = np.array(EDGE).reshape(3, 7)
    for b in (0.333333, 3.0, 2.0, 0.5, -1.0):
        out = det_pow_arr(base, b)
        assert out.shape == base.shape
        for a, got in zip(base.ravel(), out.ravel()):
            assert same(float(got), det_pow(float(a), b)), (a, b)


def test_special_cases():
    assert math.isnan(det_sin(math.inf)) and math.isnan(det_cos(-math.inf))
    assert det_exp(1000.0) == math.inf and det_exp(-math.inf) == 0.0
    assert det_log10(0.0) == -math.inf and math.isnan(det_log10(-1.0))
    assert math.isnan(det_acos(1.5))


def test_shapes_preserved():
    x = np.linspace(0.0, 1.0, 12).reshape(2, 3, 2)
    assert det_sin_arr(x).shape == (2, 3, 2)
    assert det_sin_arr(np.float64(0.5)).shape == ()
    assert det_atan2_arr(x, np.float64(1.0)).shape == (2, 3, 2)
