"""Keep the top ``bit`` bits of every byte."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image

_MASK = [-128, -64, -32, -16, -8, -4, -2, -1]


class Quantization(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.bit: int = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,bit"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        if self.bit < 1 or self.bit > 8:
            raise GlobalException("The bit number must be in [1, 8]")

        requireByteRange(self.input)
        self.output.setByteArray(self.input.getByteArray() & _MASK[self.bit - 1])

    @staticmethod
    def invoke(img: AnyImage, bit: int) -> AnyImage:
        return Quantization().preprocess(img, bit)
