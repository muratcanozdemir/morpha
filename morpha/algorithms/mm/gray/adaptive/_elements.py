"""The pixels that each pixel's own structuring element reaches."""

from __future__ import annotations

import numpy as np


def elementPairs(se: list, xdim: int, ydim: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat indices ``(x, x + p)`` for every pixel ``x`` and offset ``p`` of ``se[x][y]``,
    keeping the pairs that stay inside the image.
    """
    centres, samples = [], []
    for x in range(xdim):
        for y in range(ydim):
            for p in se[x][y].getCoords():
                if 0 <= x + p.x < xdim and 0 <= y + p.y < ydim:
                    centres.append(x + xdim * y)
                    samples.append(x + p.x + xdim * (y + p.y))
    return np.array(centres, dtype=np.intp), np.array(samples, dtype=np.intp)
