from __future__ import annotations

from morpha import _accel


def libm_ulp(n: int) -> int:
    return 0 if _accel.native is not None else n
