"""Fill the cracks marked by a mask from the pixels around them.

Each marked pixel is given the median of the pixels of the structuring element that are not
marked, working inwards where a crack is wider than the element.

References:

- Giakoumis, Nikolaidis and Pitas (2006), https://doi.org/10.1109/TIP.2005.860311
"""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ..._validate import requireNoNaN
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE

# Crack pixels filled at a time, which bounds the memory the neighbours take.
_BLOCK = 4096


class CrackRemoval(Algorithm):
    """Fill the pixels that ``mask`` marks (the ones that are not zero), each channel from the
    unmarked pixels under ``se``. The other pixels keep their values, as do marked pixels that
    no unmarked one can reach.

    Finding the cracks is left to the caller: paint them by hand, or threshold a ``GBotHat``
    (``GTopHat`` for bright cracks) with ``HysteresisThreshold``. Keep the mask tight. Every
    marked pixel is replaced, so a mask wider than the cracks loses good detail, while a crack
    it misses only stays as it was. The median does not bring back grain or texture.

    ``mask`` has one channel and the width and height of ``image``."""

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,mask,se"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        if (self.mask.getXDim(), self.mask.getYDim(), self.mask.getCDim()) != (xdim, ydim, 1):
            raise GlobalException("The mask must have one channel and the size of the image")
        requireNoNaN(self.input, self.mask)
        unknown = self.mask.getBooleanArray().reshape(ydim, xdim).copy()

        values = self.input.getDoubleArray().reshape(ydim, xdim, cdim).copy()
        offsets = np.array([(p.y, p.x) for p in self.se.getCoords()], np.intp).reshape(-1, 2)
        filled = np.zeros_like(unknown)
        while len(offsets):
            rows, cols = np.nonzero(unknown)
            updates = []
            for start in range(0, len(rows), _BLOCK):
                y, x = rows[start : start + _BLOCK], cols[start : start + _BLOCK]
                v, u = y[:, None] + offsets[:, 0], x[:, None] + offsets[:, 1]
                inside = (v >= 0) & (v < ydim) & (u >= 0) & (u < xdim)
                v, u = v.clip(0, ydim - 1), u.clip(0, xdim - 1)
                known = inside & ~unknown[v, u]
                count = known.sum(axis=1)
                some = count > 0
                # Unknown neighbours sort last, so the median is among the first ``count``.
                near = np.where(known[:, :, None], values[v, u], np.inf)[some]
                near.sort(axis=1)
                middle = (count[some] // 2)[:, None, None]
                median = np.take_along_axis(near, middle, axis=1)[:, 0]
                updates.append((y[some], x[some], median))
            if not any(len(y) for y, _, _ in updates):
                break
            for y, x, median in updates:
                values[y, x] = median
                unknown[y, x] = False
                filled[y, x] = True

        self.output = self.input.newInstanceCopy(True)
        result = self.output.getDoubleArray().reshape(ydim, xdim, cdim).copy()
        result[filled] = values[filled]
        self.output.setDoubleArray(result.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, mask: Image | np.ndarray, se: FlatSE) -> AnyImage:
        return CrackRemoval().preprocess(image, mask, se)
