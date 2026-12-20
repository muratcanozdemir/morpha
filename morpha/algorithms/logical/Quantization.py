"""Keep the top ``bit`` bits of every byte."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image

_MASK = [-128, -64, -32, -16, -8, -4, -2, -1]


class Quantization(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.bit: int | None = None
        self.output: Image | None = None
        self.inputFields = "input,bit"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        if self.bit < 1 or self.bit > 8:
            raise GlobalException("The bit number must be in [1, 8]")

        self.output.setByteArray(self.input.getByteArray() & _MASK[self.bit - 1])

    @staticmethod
    def invoke(img: Image, bit: int) -> Image:
        return Quantization().preprocess(img, bit)
