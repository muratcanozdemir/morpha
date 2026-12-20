"""The elementary functions are correctly rounded: each result is the double nearest to the
exact value, computed here with ``decimal`` at 80 digits. The inverse trigonometric functions
are fdlibm's, which promise less: within one unit in the last place. So are all of them without
the extension, which then come from the platform's libm.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, localcontext

import pytest

from morpha import _accel
from morpha import _numerics as numerics

PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")


def series(first, term_ratio):
    total, term, n = first, first, 0
    while abs(term) > Decimal("1e-75"):
        n += 1
        term *= term_ratio(n)
        total += term
    return total


def sin(x):
    x = x.remainder_near(2 * PI)
    return series(x, lambda n: -x * x / (2 * n * (2 * n + 1)))


def cos(x):
    x = x.remainder_near(2 * PI)
    return series(Decimal(1), lambda n: -x * x / ((2 * n - 1) * 2 * n))


def atan(x):
    # Halve the angle until the series converges quickly.
    halvings = 6
    for _ in range(halvings):
        x = x / (1 + (1 + x * x).sqrt())
    total, power, n = x, x, 1
    while abs(power) > Decimal("1e-75"):
        power *= -x * x
        n += 2
        total += power / n
    return total * 2**halvings


def atan2(y, x):
    if x > 0:
        return atan(y / x)
    return atan(y / x) + (PI if y >= 0 else -PI)


def acos(x):
    return atan2((1 - x * x).sqrt(), x)


def samples(low, high, count=300, seed=1):
    rng = random.Random(seed)
    return [rng.uniform(low, high) for _ in range(count)]


CASES = {
    "det_exp": (lambda x: x.exp(), samples(-700, 700)),
    "det_log": (lambda x: x.ln(), samples(1e-9, 1e6)),
    "det_log10": (lambda x: x.log10(), samples(1e-9, 1e6)),
    "det_sin": (sin, samples(-50, 50)),
    "det_cos": (cos, samples(-50, 50)),
    "det_tan": (lambda x: sin(x) / cos(x), samples(-50, 50)),
    "det_atan": (atan, samples(-50, 50)),
    "det_acos": (acos, samples(-0.999, 0.999)),
    "det_asin": (lambda x: atan(x / (1 - x * x).sqrt()), samples(-0.999, 0.999)),
}


FAITHFUL = ("det_atan", "det_acos", "det_asin")


def check(got, exact, arguments, ulps=0):
    if _accel.native is None:
        ulps = 1
    nearest = float(exact)
    assert abs(got - nearest) <= ulps * math.ulp(nearest), arguments


@pytest.mark.parametrize("name", CASES)
def test_one_argument(name):
    exact, values = CASES[name]
    function = getattr(numerics, name)
    with localcontext() as context:
        context.prec = 80
        for x in values:
            check(function(x), exact(Decimal(x)), x, int(name in FAITHFUL))


def test_atan2():
    with localcontext() as context:
        context.prec = 80
        for y, x in zip(samples(-9, 9, seed=2), samples(-9, 9, seed=3)):
            check(numerics.det_atan2(y, x), atan2(Decimal(y), Decimal(x)), (y, x), 1)


def test_pow():
    with localcontext() as context:
        context.prec = 80
        for a, b in zip(samples(1e-3, 30, seed=4), samples(-20, 20, seed=5)):
            check(numerics.det_pow(a, b), (Decimal(b) * Decimal(a).ln()).exp(), (a, b))
    assert numerics.det_pow(2.0, 10.0) == 1024.0
    assert math.isnan(numerics.det_pow(-8.0, 1 / 3))
