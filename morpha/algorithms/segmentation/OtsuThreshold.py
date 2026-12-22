"""Threshold at Otsu's level.

References:

- Otsu (1979), https://doi.org/10.1109/TSMC.1979.4310076
"""

from __future__ import annotations

import numpy as np
from typing import overload
from ..._typing import UNSET
from ..._validate import grayLevels
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...Image import Image
from .Otsu import Otsu


class OtsuThreshold(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.output: BooleanImage = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        level = Otsu.invoke(self.input, self.levels)
        self.output = BooleanImage(self.input, False)
        self.output.setBooleanArray(grayLevels(self.input, self.levels) >= level)

    @overload
    @staticmethod
    def invoke(image: Image, levels: int = ...) -> BooleanImage: ...
    @overload
    @staticmethod
    def invoke(image: np.ndarray, levels: int = ...) -> np.ndarray: ...
    @staticmethod
    def invoke(image: Image | np.ndarray, levels: int = 256) -> BooleanImage | np.ndarray:
        algorithm = OtsuThreshold()
        algorithm.levels = levels
        return algorithm.preprocess(image)
