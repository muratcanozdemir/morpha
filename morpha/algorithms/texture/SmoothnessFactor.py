"""Volume of the median-filtered image relative to the original."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ...util.Tools import Tools
from ..mm.gray.GRankFilter import GRankFilter


class SmoothnessFactor(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.size: int = UNSET
        self.inputFields = "input, size"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("size", self.size, 1)
        if self.input.getCDim() != 1:
            raise GlobalException("The input image must be grayscale")

        se = FlatSE.square(self.size)
        filtered = GRankFilter.invoke(self.input, se, len(se.getCoords()) // 2)

        self.output = fdiv(Tools.volume(filtered, 0), Tools.volume(self.input, 0))

    @staticmethod
    def invoke(image: Image | np.ndarray, size: int) -> float:
        requireForeground(image)
        return SmoothnessFactor().preprocess(image, size)
