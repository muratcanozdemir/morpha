from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from morpha._numerics import (
    det_acos,
    det_asin,
    det_atan,
    det_log,
    det_sqrt,
    fdiv,
    round_half_up,
    round_half_up_arr,
    shl32,
    shr32,
    trunc_div,
    trunc_int32,
    trunc_int32_arr,
    trunc_mod,
    wrap_int8,
    wrap_int8_arr,
)

UNARY = {
    "fsqrt": det_sqrt,
    "flog": det_log,
    "facos": det_acos,
    "fasin": det_asin,
    "fatan": det_atan,
}

GOLDEN = Path(__file__).parent / "goldens" / "numerics.txt"


def _bits(x: float) -> int:
    """IEEE-754 bit pattern, so NaN, +-Infinity and signed zero all differ."""
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def parse_double(s: str) -> float:
    return {"Infinity": float("inf"), "-Infinity": float("-inf"), "NaN": float("nan")}.get(
        s
    ) or float.fromhex(s)


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden not generated")
def test_numerics_matches_golden():
    failures = []
    rows = 0

    for n, line in enumerate(GOLDEN.read_text().splitlines(), start=1):
        f = line.split("\t")
        kind = f[0]
        rows += 1

        if kind == "round":
            d = parse_double(f[1])
            want = int(f[2])
            got = round_half_up(d)
            got_vec = int(round_half_up_arr(np.array([d]))[0])
        elif kind == "int":
            d = parse_double(f[1])
            want = int(f[2])
            got = trunc_int32(d)
            got_vec = int(trunc_int32_arr(np.array([d]))[0])
        elif kind == "byte":
            want = int(f[2])
            got = wrap_int8(int(f[1]))
            got_vec = int(wrap_int8_arr(np.array([int(f[1])]))[0])
        elif kind == "shl24":
            want = int(f[2])
            got = got_vec = shl32(int(f[1]), 24)
        elif kind == "shr24":
            want = int(f[2])
            got = got_vec = shr32(int(f[1]), 24)
        elif kind == "div":
            a, b = int(f[1]), int(f[2])
            want = (int(f[3]), int(f[4]))
            got = got_vec = (trunc_div(a, b), trunc_mod(a, b))
        elif kind == "fdiv":
            # Doubles are compared by bit pattern so that NaN, +-Infinity and signed zero are
            # all distinguished.
            want = _bits(parse_double(f[3]))
            got = got_vec = _bits(fdiv(parse_double(f[1]), parse_double(f[2])))
        elif kind in UNARY:
            want = _bits(parse_double(f[2]))
            got = got_vec = _bits(UNARY[kind](parse_double(f[1])))
        else:
            failures.append(f"line {n}: unknown row kind {kind!r}")
            continue

        if got != want:
            failures.append(f"line {n} {kind}({f[1]}) scalar: got={got} want={want}")
        if got_vec != want:
            failures.append(f"line {n} {kind}({f[1]}) vectorised: got={got_vec} want={want}")

    assert rows > 0, "golden file is empty"
    assert not failures, f"{len(failures)} of {rows} rows differ:\n  " + "\n  ".join(failures)
