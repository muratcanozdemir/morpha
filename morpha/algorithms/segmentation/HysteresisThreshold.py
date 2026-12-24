"""Keep pixels at or above the low threshold that are 8-connected to one at or above the high one."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class HysteresisThreshold(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.lowThreshold: float = UNSET
        self.highThreshold: float = UNSET
        self.inputFields = "input,lowThreshold,highThreshold"
        self.outputFields = "output"

    def execute(self) -> None:
        low, high = self.lowThreshold, self.highThreshold
        if low >= high:
            raise GlobalException("Low threshold must be inferior to high threshold")
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        pixels = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        result = np.zeros_like(pixels)
        for c in range(cdim):
            # The tolerance of ``Threshold``: the byte k reads a hair below k / 255. The first
            # test of each is for infinities, whose difference is NaN.
            channel = pixels[:, :, c]
            with np.errstate(invalid="ignore"):
                weak = (channel >= low) | (channel - low >= -1.0e-8)
                strong = (channel >= high) | (channel - high >= -1.0e-8)
            stack = list(zip(*np.nonzero(strong)))
            kept = strong.copy()
            while stack:
                y, x = stack.pop()
                for v in range(max(y - 1, 0), min(y + 2, ydim)):
                    for u in range(max(x - 1, 0), min(x + 2, xdim)):
                        if weak[v, u] and not kept[v, u]:
                            kept[v, u] = True
                            stack.append((v, u))
            result[:, :, c] = kept
        self.output = self.input.newInstance(False)
        self.output.setDoubleArray(result.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, lowThreshold: float, highThreshold: float) -> AnyImage:
        return HysteresisThreshold().preprocess(image, lowThreshold, highThreshold)
