"""The Rust kernel behind the vector maximum and minimum (``src/vector.rs``)."""

from __future__ import annotations

import numpy as np

from .... import _accel
from ....Image import Image
from ....util.ordering import EuclideanNorm, Lexico, Ordering, ReverseLexico

# Exactly these classes: a subclass may compare differently.
_ORDERS = {Lexico: 0, ReverseLexico: 1, EuclideanNorm: 2}


def vector_extremum(
    source: Image, target: Image, offsets: list, ordering: Ordering, maximum: bool
) -> bool:
    """Write into ``target`` the greatest (or least) vector of ``source`` at ``offsets`` around
    each pixel, ignoring those outside the image. Returns False where the Python code must do it."""
    native = _accel.native
    order = _ORDERS.get(type(ordering))  # type: ignore[arg-type]
    if native is None or order is None:
        return False
    result = native.vector_extremum(
        source.getDoubleArray().astype("<f8").tobytes(),
        source.getXDim(),
        source.getYDim(),
        source.getCDim(),
        offsets,
        order,
        maximum,
    )
    target.setDoubleArray(np.frombuffer(result, dtype="<f8"))
    return True
