"""``pixel ** power`` (gamma correction)."""

from __future__ import annotations

from ..._numerics import det_pow_arr
from ...Algorithm import Algorithm
from ...Image import Image


class Power(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.power: float | None = None
        self.inputFields = "input,power"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(True)
        self.output.setDoubleArray(det_pow_arr(self.output.getDoubleArray(), self.power))

    @staticmethod
    def invoke(image: Image, power: float) -> Image:
        return Power().preprocess(image, power)
