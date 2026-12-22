"""The component search of ``ConnectedComponents`` and ``GrayConnectedComponents`` in Rust."""

from __future__ import annotations

import numpy as np

from ... import _accel
from ..._numerics import Point


def componentsNative(
    values: np.ndarray, xdim: int, ydim: int, offsets: list, background: int | None
) -> list[list[Point]] | None:
    """The components of the flat ``values`` as lists of pixels, in the order the Python search
    visits them (``src/components.rs``), or None where the Python code must do it."""
    native = _accel.native
    if native is None:
        return None
    rawOrder, rawSizes = native.connected_components(
        values.astype("<i8").tobytes(), xdim, ydim, [(n.x, n.y) for n in offsets], background
    )
    order = np.frombuffer(rawOrder, dtype="<u8").astype(np.int64)
    ys, xs = np.divmod(order, max(xdim, 1))
    pixels = list(map(Point, xs.tolist(), ys.tolist()))
    ends = np.cumsum(np.frombuffer(rawSizes, dtype="<u8")).tolist()
    return [pixels[start:end] for start, end in zip([0, *ends], ends)]
