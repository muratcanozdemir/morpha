"""``True`` where a pixel is at least the threshold."""

from __future__ import annotations

import numpy as np
from typing import overload
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...Image import Image


class Threshold(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: BooleanImage = UNSET
        self.input: Image = UNSET
        self.threshold: float = UNSET
        self.inputFields = "input, threshold"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = BooleanImage(self.input, False)
        # At least the threshold, within 1e-8. The first test is for infinities, whose
        # difference is NaN; NaN pixels fail both.
        pixels = self.input.getDoubleArray()
        with np.errstate(invalid="ignore"):
            near = (pixels - self.threshold) >= -1.0e-8
        self.output.setBooleanArray((pixels >= self.threshold) | near)

    @overload
    @staticmethod
    def invoke(image: Image, threshold: float) -> BooleanImage: ...
    @overload
    @staticmethod
    def invoke(image: np.ndarray, threshold: float) -> np.ndarray: ...
    @staticmethod
    def invoke(image: Image | np.ndarray, threshold: float) -> BooleanImage | np.ndarray:
        return Threshold().preprocess(image, threshold)
