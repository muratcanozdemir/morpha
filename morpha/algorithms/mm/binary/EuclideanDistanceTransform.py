"""Exact Euclidean distance from every true pixel to the nearest false pixel."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....DoubleImage import DoubleImage
from ....Image import Image


class EuclideanDistanceTransform(Algorithm):
    """Each channel is thresholded as a boolean image. A false pixel gets 0 and a true pixel
    the distance, in pixels, to the nearest false one. Outside the image counts as false, as
    in ``DistanceTransform``, so a true pixel on the border is at distance 1 or more. The
    result is a ``DoubleImage``: it is exact and does not saturate at 255.
    """

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        mask = self.input.getBooleanArray().reshape(ydim, xdim, cdim)
        out = np.zeros((ydim, xdim, cdim), dtype=np.float64)
        for c in range(cdim):
            out[:, :, c] = np.sqrt(self._squaredDistance(mask[:, :, c]))
        self.output = DoubleImage(self.input, False)
        self.output.setDoubleArray(out.reshape(-1))

    @staticmethod
    def _squaredDistance(mask: np.ndarray) -> np.ndarray:
        # A frame of false pixels stands for the outside, and keeps every distance finite.
        padded = np.pad(mask, 1, constant_values=False)
        return _squaredDistanceToSources(~padded)[1:-1, 1:-1]

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return EuclideanDistanceTransform().preprocess(image)


def _squaredDistanceToSources(sources: np.ndarray) -> np.ndarray:
    """Squared distance from every pixel to the nearest ``True`` pixel of ``sources``.

    At least one pixel must be a source; the result is ``float64``.
    """
    ydim, xdim = sources.shape
    far = ydim + xdim
    # Distance to the nearest source in the same column, by two sweeps over the rows.
    column = np.where(sources, 0, far).astype(np.int64)
    for y in range(1, ydim):
        column[y] = np.minimum(column[y], column[y - 1] + 1)
    for y in range(ydim - 2, -1, -1):
        column[y] = np.minimum(column[y], column[y + 1] + 1)
    # Along each row, the nearest source is the best of the column distances at
    # horizontal offset d, plus d. A larger offset than the best distance so far cannot
    # help, so the loop stops there.
    # int32 holds every squared distance while (ydim + xdim) ** 2 < 2 ** 31.
    dtype = np.int32 if far < 46341 else np.int64
    best = (column * column).astype(dtype)
    squared = best.copy()
    candidate = np.empty_like(best)
    d = 1
    while d < xdim and d * d < int(best.max()):
        np.add(squared, d * d, out=candidate)
        np.minimum(best[:, d:], candidate[:, :-d], out=best[:, d:])
        np.minimum(best[:, :-d], candidate[:, d:], out=best[:, :-d])
        d += 1
    return best.astype(np.float64)
