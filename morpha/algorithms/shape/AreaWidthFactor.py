"""Fraction of the shape area in each of ``slides`` horizontal bands."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ._util import bands


class AreaWidthFactor(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.slides: int = UNSET
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        area = Tools.volume(self.input, 0)
        self.output = [fdiv(Tools.volume(band, 0), area) for band in bands(self.input, self.slides)]

    @staticmethod
    def invoke(img: Image | np.ndarray, slides: int) -> list[float]:
        requireForeground(img)
        return AreaWidthFactor().preprocess(img, slides)
