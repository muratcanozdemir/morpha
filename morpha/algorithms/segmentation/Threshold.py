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
        # Tools.cmpr(pixel, threshold) >= 0 is equivalent to
        # (pixel - threshold) >= -1e-8: within the epsilon band cmpr returns
        # 0 (kept), above it returns 1 (kept), below it returns -1 (dropped).
        # NaN pixels compare False either way (cmpr's else-branch returns -1
        # for a NaN diff since both epsilon-band comparisons are False, and
        # NumPy's `>=` on NaN is also False), so no extra NaN handling needed.
        pixels = self.input.getDoubleArray()
        self.output.setBooleanArray((pixels - self.threshold) >= -1.0e-8)

    @overload
    @staticmethod
    def invoke(image: Image, threshold: float) -> BooleanImage: ...
    @overload
    @staticmethod
    def invoke(image: np.ndarray, threshold: float) -> np.ndarray: ...
    @staticmethod
    def invoke(image: Image | np.ndarray, threshold: float) -> BooleanImage | np.ndarray:
        return Threshold().preprocess(image, threshold)
