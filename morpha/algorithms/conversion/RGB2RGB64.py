"""Quantise each channel to 4 levels (64 colours)."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class RGB2RGB64(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input.getXDim(), self.input.getYDim(), 3)

        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus RGB image")

        # trunc_div(v, 64) == v // 64 for the non-negative v this always sees
        # (getXYCByte's range is [0, 255]), so plain floor-division is safe
        # here without needing an trunc_div_arr helper.
        requireByteRange(self.input)
        rgb = self.input.getByteArray()
        self.output.setByteArray((rgb // 64) * 64)

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2RGB64().preprocess(image)
