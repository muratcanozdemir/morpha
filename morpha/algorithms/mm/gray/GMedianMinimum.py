"""Replace a pixel by the neighbourhood minimum where the neighbourhood median exceeds it."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE


class GMedianMinimum(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        if not self.se.getCoords():
            # No neighbourhood, so no pixel has a median above it.
            self.output = self.input.newInstance(True)
            return
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        self.cdim = self.output.getCDim()

        result = self._filter(self.input.getDoubleArray(), self.se.getCoords())
        self.output.setDoubleArray(result.reshape(-1))

    def _filter(self, img: np.ndarray, coords) -> np.ndarray:
        img = img.reshape(self.ydim, self.xdim, self.cdim)

        stack = np.full((len(coords), self.ydim, self.xdim, self.cdim), np.nan, dtype=np.float64)
        validCount = np.zeros((self.ydim, self.xdim), dtype=np.int64)
        for i, p in enumerate(coords):
            dx, dy = -p.x, -p.y
            ys, ye = max(0, -dy), min(self.ydim, self.ydim - dy)
            xs, xe = max(0, -dx), min(self.xdim, self.xdim - dx)
            if ye <= ys or xe <= xs:
                continue
            stack[i, ys:ye, xs:xe, :] = img[ys + dy : ye + dy, xs + dx : xe + dx, :]
            validCount[ys:ye, xs:xe] += 1

        stack.sort(axis=0)

        medianIdx = np.broadcast_to(
            (validCount // 2)[None, :, :, None], (1, self.ydim, self.xdim, self.cdim)
        )
        median = np.take_along_axis(stack, medianIdx, axis=0)[0]
        minimum = stack[0]

        current = img
        return np.where(median > current, minimum, current)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GMedianMinimum().preprocess(image, se)
