from __future__ import annotations

import math

import numpy as np

from . import _accel

INT_MIN = -2147483648
INT_MAX = 2147483647
LONG_MIN = -(2**63)
LONG_MAX = 2**63 - 1

DOUBLE_MAX_VALUE = 1.7976931348623157e308


def round_offset(a: float) -> int:
    """Round a finite offset half away from zero, so that opposite offsets round alike. The
    tolerance absorbs the error of cosines such as ``cos(pi / 3) = 0.5000000000000001``.
    """
    return int(math.copysign(math.floor(abs(a) + 0.5 + 1.0e-9), a))


def round_half_up(a: float) -> int:
    """Round half toward +infinity."""
    if a != a:  # NaN
        return 0
    if a == math.inf:
        return LONG_MAX
    if a == -math.inf:
        return LONG_MIN
    f = math.floor(a)
    if a - f >= 0.5:
        f += 1
    return _clamp_long(f)


def round_half_up_arr(a: np.ndarray) -> np.ndarray:
    """Elementwise :func:`round_half_up` over a float array, returning int64."""
    a = np.asarray(a, dtype=np.float64)
    finite = np.isfinite(a)
    # Compute only where finite; infinities and NaN are patched in by the
    # clamp below, and evaluating floor()/subtraction on them raises warnings.
    safe = np.where(finite, a, 0.0)
    f = np.floor(safe)
    out = np.where(safe - f >= 0.5, f + 1.0, f)
    out = np.where(finite, out, a)  # restore +-inf / NaN for the clamp
    return _clamp_long_arr(out)


def _clamp_long(v: int) -> int:
    if v < LONG_MIN:
        return LONG_MIN
    if v > LONG_MAX:
        return LONG_MAX
    return v


def _clamp_long_arr(v: np.ndarray) -> np.ndarray:
    # float(LONG_MAX) rounds UP to 2**63, which is not representable as int64
    # and wraps to LONG_MIN on cast. Saturate explicitly instead of relying on
    # a float clip boundary.
    two63 = 9223372036854775808.0  # 2**63, exactly representable
    hi = v >= two63
    lo = v <= -two63
    nan = np.isnan(v)
    safe = np.where(hi | lo | nan, 0.0, v).astype(np.int64)
    safe = np.where(hi, LONG_MAX, safe)
    safe = np.where(lo, LONG_MIN, safe)
    return np.where(nan, 0, safe)


# Python's int() truncates toward zero too, but raises on NaN/inf and never saturates.


def split_fields(s: str, sep: str) -> list[str]:
    if s == "":
        return [""]
    parts = s.split(sep)
    while parts and parts[-1] == "":
        parts.pop()
    return parts


def trunc_int32(a: float) -> int:
    if a != a:  # NaN
        return 0
    if a >= INT_MAX:
        return INT_MAX
    if a <= INT_MIN:
        return INT_MIN
    return int(a)


def trunc_int32_arr(a: np.ndarray) -> np.ndarray:
    """Elementwise :func:`trunc_int32` over a float array, returning int32."""
    a = np.asarray(a, dtype=np.float64)
    out = np.trunc(a)
    out = np.where(np.isnan(a), 0.0, out)
    out = np.clip(out, float(INT_MIN), float(INT_MAX))
    return out.astype(np.int32)


def wrap_int8(v: int) -> int:
    return ((int(v) + 128) & 0xFF) - 128


def wrap_int8_arr(a: np.ndarray) -> np.ndarray:
    """Elementwise :func:`wrap_int8` over an integer array, returning int8."""
    a = np.asarray(a, dtype=np.int64)
    return (((a + 128) & 0xFF) - 128).astype(np.int8)


def to_float32(a: float) -> float:
    with np.errstate(over="ignore"):
        # A magnitude beyond float range is expected to silently overflow to +-Infinity here
        # rather than warn -- pytest's filterwarnings turns RuntimeWarning into an error
        # project-wide.
        return float(np.float32(a))


def float32_div(a: float, b: float) -> float:
    """Single-precision ``a / b``; a zero divisor gives an infinity or NaN."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return float(np.float32(a) / np.float32(b))


def wrap_int32(v: int) -> int:
    return ((int(v) + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def wrap_int32_arr(a: np.ndarray) -> np.ndarray:
    """Elementwise :func:`wrap_int32` over an integer array, returning int32."""
    a = np.asarray(a, dtype=np.int64)
    return (((a + 0x80000000) & 0xFFFFFFFF) - 0x80000000).astype(np.int32)


def shl32(v: int, n: int) -> int:
    return wrap_int32(int(v) << (n & 31))


def shr32(v: int, n: int) -> int:
    return wrap_int32(v) >> (n & 31)


def ushr32(v: int, n: int) -> int:
    return wrap_int32((wrap_int32(v) & 0xFFFFFFFF) >> (n & 31))


# Python's `//` floors and `%` takes the sign of the divisor. These agree for non-negative
# operands and diverge silently otherwise.


def trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def trunc_mod(a: int, b: int) -> int:
    return a - trunc_div(a, b) * b


def fdiv(a: float, b: float) -> float:
    if b == 0.0:
        a = float(a)
        if a != a or a == 0.0:
            return math.nan
        # Sign of the result follows the signs of both operands, including
        # the sign of a negative zero divisor.
        neg = (math.copysign(1.0, a) < 0) != (math.copysign(1.0, b) < 0)
        return -math.inf if neg else math.inf
    return a / b


def fdiv_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    zero_b = b == 0.0
    if np.any(zero_b):
        nan_or_zero_a = np.isnan(a) | (a == 0.0)
        sign = np.copysign(1.0, a) * np.copysign(1.0, b)
        special = np.where(nan_or_zero_a, np.nan, np.inf * sign)
        out = np.where(zero_b, special, out)
    return out


_NATIVE = _accel.native


def _backend(name: str):
    return getattr(_NATIVE, name) if _NATIVE is not None else getattr(math, name)


_sin = _backend("sin")
_cos = _backend("cos")
_tan = _backend("tan")
_asin = _backend("asin")
_acos = _backend("acos")
_atan = _backend("atan")
_atan2 = _backend("atan2")
_exp = _backend("exp")
_log = _backend("log")
_log10 = _backend("log10")
_pow = _backend("pow")


def _native_map(name: str, fn, *arrays: np.ndarray) -> np.ndarray:
    """Elementwise ``fn`` (a scalar ``det_*`` wrapper) over broadcast float64 arrays. Without it,
    :func:`_libm_map`.
    """
    if _NATIVE is None:
        return _libm_map(fn, *arrays)
    arrs = np.broadcast_arrays(*[np.asarray(a, dtype=np.float64) for a in arrays])
    shape = arrs[0].shape
    raw = getattr(_NATIVE, name + "_arr")(
        *[np.ascontiguousarray(a, dtype="<f8").tobytes() for a in arrs]
    )
    return np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(shape)


def _libm_map(fn, *arrays: np.ndarray) -> np.ndarray:
    arrs = [np.asarray(a, dtype=np.float64) for a in arrays]
    with np.errstate(all="ignore"):
        out = np.frompyfunc(fn, len(arrs), 1)(*arrs)
    return np.asarray(out, dtype=np.float64)


def det_sqrt(x: float) -> float:
    if x != x or x < 0.0:
        return math.nan
    return math.sqrt(x)


def det_log(x: float) -> float:
    if x != x or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    return _log(x)


def det_log10(x: float) -> float:
    if x != x or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    return _log10(x)


def det_log10_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_log10` (see :func:`_native_map`), not ``np.log10``,
    whose SIMD kernels are CPU-dependent."""
    return _native_map("log10", det_log10, x)


def det_log_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_log` (see :func:`_native_map`)."""
    return _native_map("log", det_log, x)


def det_pow(a: float, b: float) -> float:
    if b == 0.0:
        return 1.0
    if b == 1.0:
        return a
    if b != b:
        return math.nan
    if a != a:
        return math.nan
    if (a == 1.0 or a == -1.0) and math.isinf(b):
        return math.nan
    if math.isinf(b):
        if abs(a) > 1.0:
            return math.inf if b > 0.0 else 0.0
        return 0.0 if b > 0.0 else math.inf
    if math.isinf(a):
        if a > 0.0:
            return math.inf if b > 0.0 else 0.0
        odd = _is_odd_integer(b)
        if b > 0.0:
            return -math.inf if odd else math.inf
        return -0.0 if odd else 0.0
    if a == 0.0:
        neg_zero = math.copysign(1.0, a) < 0.0
        if not neg_zero:
            return 0.0 if b > 0.0 else math.inf
        odd = _is_odd_integer(b)
        if b > 0.0:
            return -0.0 if odd else 0.0
        return -math.inf if odd else math.inf
    if a < 0.0 and b != math.floor(b):
        return math.nan
    try:
        return _pow(a, b)
    except OverflowError:
        if a < 0.0 and _is_odd_integer(b):
            return -math.inf
        return math.inf
    except ValueError:
        return math.nan


def _is_odd_integer(b: float) -> bool:
    return b == math.floor(b) and (abs(b) % 2.0) == 1.0


def det_pow_arr(a: np.ndarray, b: float) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = float(b)

    if b == 0.0:
        return np.ones_like(a)
    if b == 1.0:
        return a.copy()
    if b != b:  # NaN exponent
        return np.full_like(a, math.nan)

    nan_a = np.isnan(a)

    if math.isinf(b):
        pos_branch = math.inf if b > 0.0 else 0.0
        neg_branch = 0.0 if b > 0.0 else math.inf
        with np.errstate(invalid="ignore"):
            abs_gt1 = np.abs(a) > 1.0
        one_mask = (a == 1.0) | (a == -1.0)
        out = np.where(abs_gt1, pos_branch, neg_branch)
        out = np.where(one_mask, math.nan, out)
        out = np.where(nan_a, math.nan, out)
        return out

    # b is finite, nonzero, and not one: every b-only quantity below is a
    # scalar, computed once.
    b_odd = _is_odd_integer(b)
    b_is_integer = b == math.floor(b)
    b_pos = b > 0.0

    pos_inf_val = math.inf if b_pos else 0.0
    neg_inf_val = (-math.inf if b_odd else math.inf) if b_pos else (-0.0 if b_odd else 0.0)
    pos_zero_val = 0.0 if b_pos else math.inf
    neg_zero_val = (-0.0 if b_odd else 0.0) if b_pos else (-math.inf if b_odd else math.inf)

    inf_a = np.isinf(a)
    zero_a = a == 0.0
    neg_zero_a = np.signbit(a)
    neg_noninteger = (a < 0.0) & (not b_is_integer)

    special = nan_a | inf_a | zero_a | neg_noninteger
    out = np.empty_like(a)
    generic_idx = np.flatnonzero(~special)
    # `.flat` so any array shape works (flatnonzero yields flat indices).
    a_flat, out_flat = a.flat, out.flat
    if _NATIVE is not None:
        # The generic elements in one native call: the same correctly rounded pow as the
        # scalar det_pow.
        base = np.ascontiguousarray(a_flat[generic_idx], dtype="<f8")
        res = np.frombuffer(_NATIVE.pow_arr(base.tobytes(), b), dtype="<f8")
        out_flat[generic_idx] = res
        generic_idx = ()
    for j in generic_idx:
        av = float(a_flat[j])
        try:
            out_flat[j] = _pow(av, b)
        except OverflowError:
            out_flat[j] = -math.inf if (av < 0.0 and b_odd) else math.inf
        except ValueError:
            out_flat[j] = math.nan

    out = np.where(neg_noninteger, math.nan, out)
    out = np.where(zero_a, np.where(neg_zero_a, neg_zero_val, pos_zero_val), out)
    out = np.where(inf_a, np.where(a > 0.0, pos_inf_val, neg_inf_val), out)
    out = np.where(nan_a, math.nan, out)
    return out


def det_acos(x: float) -> float:
    if x != x or x < -1.0 or x > 1.0:
        return math.nan
    return _acos(x)


def det_acos_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_acos` (see :func:`_native_map`)."""
    return _native_map("acos", det_acos, x)


def det_asin(x: float) -> float:
    if x != x or x < -1.0 or x > 1.0:
        return math.nan
    return _asin(x)


def det_asin_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_asin` (see :func:`_native_map`)."""
    return _native_map("asin", det_asin, x)


def det_atan(x: float) -> float:
    if x != x:
        return math.nan
    return _atan(x)


def det_atan_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_atan` (see :func:`_native_map`)."""
    return _native_map("atan", det_atan, x)


def det_atan2(y: float, x: float) -> float:
    if y != y or x != x:
        return math.nan
    return _atan2(y, x)


def det_atan2_arr(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_atan2` (see :func:`_native_map`)."""
    return _native_map("atan2", det_atan2, y, x)


def det_sin(x: float) -> float:
    if x != x or math.isinf(x):
        return math.nan
    return _sin(x)


def det_cos(x: float) -> float:
    if x != x or math.isinf(x):
        return math.nan
    return _cos(x)


def det_tan(x: float) -> float:
    if x != x or math.isinf(x):
        return math.nan
    return _tan(x)


def det_exp(x: float) -> float:
    try:
        return _exp(x)
    except OverflowError:
        return math.inf


def det_sin_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_sin` (see :func:`_native_map`)."""
    return _native_map("sin", det_sin, x)


def det_cos_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_cos` (see :func:`_native_map`)."""
    return _native_map("cos", det_cos, x)


def det_tan_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_tan` (see :func:`_native_map`)."""
    return _native_map("tan", det_tan, x)


def det_exp_arr(x: np.ndarray) -> np.ndarray:
    """Elementwise :func:`det_exp` (see :func:`_native_map`)."""
    return _native_map("exp", det_exp, x)


class Point:
    __slots__ = ("x", "y")

    def __init__(self, x: int = 0, y: int = 0):
        if isinstance(x, Point):
            self.x, self.y = x.x, x.y
        else:
            self.x = int(x)
            self.y = int(y)

    def setLocation(self, x: int, y: int) -> None:
        self.x = int(x)
        self.y = int(y)

    def getX(self) -> float:
        return float(self.x)

    def getY(self) -> float:
        return float(self.y)

    def distance(self, other: Point) -> float:
        dx = float(self.x - other.x)
        dy = float(self.y - other.y)
        return math.sqrt(dx * dx + dy * dy)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Point) and self.x == other.x and self.y == other.y

    def __hash__(self) -> int:
        return hash((self.x, self.y))

    def __repr__(self) -> str:
        return f"Point(x={self.x},y={self.y})"


__all__ = [
    "byte_to_level",
    "level_to_byte",
    "DOUBLE_MAX_VALUE",
    "INT_MAX",
    "INT_MIN",
    "LONG_MAX",
    "LONG_MIN",
    "Point",
    "Point2D",
    "trunc_div",
    "trunc_mod",
    "wrap_int32",
    "wrap_int32_arr",
    "shl32",
    "shr32",
    "ushr32",
    "det_acos",
    "det_acos_arr",
    "det_asin",
    "det_asin_arr",
    "det_atan",
    "det_atan2",
    "det_atan2_arr",
    "det_atan_arr",
    "det_cos",
    "det_cos_arr",
    "det_exp",
    "det_exp_arr",
    "wrap_int8",
    "wrap_int8_arr",
    "fdiv",
    "fdiv_arr",
    "to_float32",
    "float32_div",
    "trunc_int32",
    "trunc_int32_arr",
    "det_log",
    "det_log10",
    "det_log10_arr",
    "det_log_arr",
    "det_pow",
    "det_pow_arr",
    "round_half_up",
    "round_half_up_arr",
    "det_sin",
    "det_sin_arr",
    "split_fields",
    "det_sqrt",
    "det_tan",
    "det_tan_arr",
]


class Point2D:
    """Mutable 2-D floating point."""

    __slots__ = ("x", "y")

    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.x = float(x)
        self.y = float(y)

    def getX(self) -> float:
        return self.x

    def getY(self) -> float:
        return self.y

    def setLocation(self, x: float, y: float) -> None:
        self.x = float(x)
        self.y = float(y)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Point2D) and self.x == other.x and self.y == other.y

    def __hash__(self) -> int:
        return hash((self.x, self.y))

    def __repr__(self) -> str:
        return f"Point2D(x={self.x},y={self.y})"


# An integer level holds a double: the smallest int32 is 0.0 and the largest 1.0.
_LEVEL_STEPS = 4294967295.0

# int32 levels per grey level: 255 * 0x01010101 == 2**32 - 1, so byte b and the double b / 255
# stand for the same int32 level.
_BYTE_STEP = 0x01010101


def byte_to_level(b):
    """The int32 level of a byte (scalar or int64 array), taken modulo 256."""
    return (b & 255) * _BYTE_STEP + INT_MIN


def level_to_byte(v):
    """The nearest byte of an int32 level (scalar or int64 array)."""
    return (v - INT_MIN + _BYTE_STEP // 2) // _BYTE_STEP


def level_to_double(v):
    """The double an int32 level (scalar or int64 array) stands for."""
    return (v - INT_MIN) / _LEVEL_STEPS


def double_to_level(p: float) -> int:
    """The nearest int32 level of a double, saturating outside [0, 1]; NaN is level 0."""
    scaled = p * _LEVEL_STEPS + INT_MIN
    if scaled != scaled:
        return 0
    return int(round(min(max(scaled, INT_MIN), INT_MAX)))


def double_to_level_arr(a: np.ndarray) -> np.ndarray:
    """Elementwise :func:`double_to_level`, returning int32."""
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.rint(np.asarray(a, np.float64) * _LEVEL_STEPS + INT_MIN)
    return trunc_int32_arr(scaled)
