"""The numeric helpers against IEEE 754, C99 Annex F and integer arithmetic."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest

from morpha import _numerics as num

SPECIALS = [
    -math.inf,
    -3.0,
    -2.5,
    -2.0,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    math.inf,
    math.nan,
]


def _same(got: float, expected: float) -> None:
    """Special values exactly, signs of zeros included; the rest to rounding."""
    if math.isnan(expected):
        assert math.isnan(got)
    elif expected == 0.0 or math.isinf(expected):
        assert got == expected
        assert math.copysign(1.0, got) == math.copysign(1.0, expected)
    else:
        assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "ours, theirs",
    [
        (num.det_sqrt, np.sqrt),
        (num.det_log, np.log),
        (num.det_log10, np.log10),
        (num.det_exp, np.exp),
        (num.det_sin, np.sin),
        (num.det_cos, np.cos),
        (num.det_tan, np.tan),
        (num.det_asin, np.arcsin),
        (num.det_acos, np.arccos),
        (num.det_atan, np.arctan),
    ],
)
def test_functions_of_one_argument_on_special_values(ours, theirs):
    with np.errstate(all="ignore"):
        for x in SPECIALS:
            _same(ours(x), float(theirs(x)))


@pytest.mark.parametrize(
    "ours, scalar",
    [
        (num.det_log_arr, num.det_log),
        (num.det_log10_arr, num.det_log10),
        (num.det_exp_arr, num.det_exp),
        (num.det_sin_arr, num.det_sin),
        (num.det_cos_arr, num.det_cos),
        (num.det_tan_arr, num.det_tan),
        (num.det_asin_arr, num.det_asin),
        (num.det_acos_arr, num.det_acos),
        (num.det_atan_arr, num.det_atan),
    ],
)
def test_array_functions_equal_the_scalar_ones(ours, scalar):
    x = np.array(SPECIALS).reshape(3, 5)
    got = ours(x)
    assert got.shape == x.shape
    for value, result in zip(x.ravel(), got.ravel()):
        _same(float(result), scalar(float(value)))


def test_pow_and_atan2_on_special_values():
    with np.errstate(all="ignore"):
        for a, b in product(SPECIALS, SPECIALS):
            _same(num.det_atan2(a, b), float(np.arctan2(a, b)))
            # Unlike C99, 1 to an infinite or NaN power is undefined here, as -1 to an infinite one.
            if abs(a) == 1.0 and (math.isinf(b) or (a == 1.0 and b != b)):
                expected = math.nan
            elif b == 0.5 and a in (0.0, -math.inf):
                expected = abs(a)  # NumPy takes the square root, which keeps the sign or is NaN
            else:
                expected = float(np.power(a, b))
            _same(num.det_pow(a, b), expected)


def test_pow_overflow_keeps_the_sign_of_an_odd_power():
    assert num.det_pow(10.0, 400.0) == math.inf
    assert num.det_pow(-10.0, 400.0) == math.inf
    assert num.det_pow(-10.0, 401.0) == -math.inf


def test_division_follows_ieee():
    a, b = np.array(list(product(SPECIALS, SPECIALS))).T
    with np.errstate(all="ignore"):
        expected = a / b
        for x, y, e in zip(a, b, expected):
            _same(num.fdiv(float(x), float(y)), float(e))
        for got, e in zip(num.fdiv_arr(a, b), expected):
            _same(float(got), float(e))


def test_division_of_arrays_by_zero_does_not_warn():
    with np.errstate(divide="raise", invalid="raise"):
        out = num.fdiv_arr(np.array([1.0, 0.0]), np.array([0.0, 0.0]))
    assert out[0] == math.inf and math.isnan(out[1])


def test_integer_division_truncates_toward_zero():
    for a, b in product(range(-7, 8), [-3, -2, -1, 1, 2, 3]):
        assert num.trunc_div(a, b) == int(a / b)
        assert num.trunc_mod(a, b) == int(math.fmod(a, b))


def test_nan_becomes_zero():
    assert num.round_half_up(math.nan) == 0
    assert num.trunc_int32(math.nan) == 0
    assert num.double_to_level(math.nan) == -(2**31) + 2**31
    values = np.array([math.nan, math.inf, -math.inf, 2.9, -2.9])
    assert num.trunc_int32_arr(values).tolist() == [0, 2**31 - 1, -(2**31), 2, -2]


def test_offsets_round_half_away_from_zero_with_a_tolerance():
    for a in [0.4, 0.5, 1.5, 2.5 - 1e-12, 2.4]:
        expected = math.floor(a + 0.5 + 1e-9)
        assert num.round_offset(a) == expected
        assert num.round_offset(-a) == -expected


def test_points():
    assert num.Point2D() == num.Point2D(0.0, 0.0)
    assert num.Point2D(1.0, 2.0) != num.Point2D(2.0, 1.0)
    assert hash(num.Point2D(1.0, 2.0)) == hash(num.Point2D(1.0, 2.0))
    assert hash(num.Point(1, 2)) == hash(num.Point(1, 2))
    assert num.Point(1, 2).distance(num.Point(4, 6)) == 5.0
