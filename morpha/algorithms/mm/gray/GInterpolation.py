"""Morphological interpolation between two images by repeated medians, giving
``2 ** (length + 1) + 1`` frames.
"""

from __future__ import annotations

import numpy as np
from typing import overload
from ...._typing import UNSET
from ...._numerics import det_pow, trunc_int32
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from .GMedianImage import GMedianImage


class GInterpolation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[Image | None] = UNSET
        self.input1: Image = UNSET
        self.input2: Image = UNSET
        self.length: int = UNSET
        self.inputFields = "input1, input2, length"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.input1.hasSameDimensionsAs(self.input2):
            raise GlobalException("The arguments must have the same dimensions")

        if self.length < 0:
            raise GlobalException("The sequence length must not be negative")

        length = 2 * trunc_int32(det_pow(2.0, self.length)) + 1

        self.output = [None] * length

        self.output[0] = self.input1
        self.output[length - 1] = self.input2

        self._fillIntermediateFrames(self.output, 0, length - 1)

    def _fillIntermediateFrames(self, output: list[Image | None], index1: int, index2: int) -> None:
        index = index1 + (index2 - index1) // 2
        if output[index] is not None:
            return
        first, last = output[index1], output[index2]
        assert first is not None and last is not None
        tmp = GMedianImage.invoke(first, last)
        output[index] = tmp

        self._fillIntermediateFrames(output, index1, index)
        self._fillIntermediateFrames(output, index, index2)

    @overload
    @staticmethod
    def invoke(image: Image, image2: Image, length: int) -> list[Image | None]: ...
    @overload
    @staticmethod
    def invoke(image: np.ndarray, image2: np.ndarray, length: int) -> list[np.ndarray | None]: ...
    @staticmethod
    def invoke(
        image: Image | np.ndarray, image2: Image | np.ndarray, length: int
    ) -> list[Image | None] | list[np.ndarray | None]:
        return GInterpolation().preprocess(image, image2, length)
