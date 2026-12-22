"""Adaptive erosion."""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireSEGrid
from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .....util.se import FlatSE
from ._elements import elementPairs


class AErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: list[list[FlatSE]] = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        requireSEGrid(self.se, self.input)
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        self.cdim = self.output.getCDim()
        if self.cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        self._executeGeneral()

    def _executeGeneral(self) -> None:
        """``min(f[x + p])`` over the offsets ``p`` of the element at ``x``, as ``GErosion``
        does with one element. Samples outside the image and NaN are skipped.
        """
        img = self.input.getDoubleArray().reshape(self.ydim, self.xdim)
        centres, samples = elementPairs(self.se, self.xdim, self.ydim)
        result = np.full(img.size, np.nan)
        np.fmin.at(result, centres, img.reshape(-1)[samples])
        self.output.setDoubleArray(np.where(np.isnan(result), img.reshape(-1), result))

    @staticmethod
    def invoke(image: AnyImage, se: list[list[FlatSE]]) -> AnyImage:
        return AErosion().preprocess(image, se)
