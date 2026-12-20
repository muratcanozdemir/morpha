"""Mean and standard deviation of rotation-invariant Gabor responses at several scales."""

from __future__ import annotations

from ..._numerics import trunc_div
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..linear.RotationInvariantGabor import RotationInvariantGabor
from ..statistical.Mean import Mean
from ..statistical.SDev import SDev

_ORIENTATIONS = [
    0.0,
    1.047197551196598,
    2.094395102393195,
    3.141592653589793,
    4.188790204786391,
    5.235987755982989,
]


class RotationInvariantGaborFeatures(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.scales: int | None = None
        self.inputFields = "input,scales"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        if self.scales < 1:
            raise GlobalException("Invalid scale count")

        self.output = [0.0] * (self.scales * 2)
        for i in range(1, self.scales + 1):
            dim = trunc_div(i * 60, self.scales) + 1
            tmp = RotationInvariantGabor.invoke(
                self.input, 1.0, _ORIENTATIONS, 0.0, 0.5, 1.0, dim, dim
            )
            mean = Mean.invoke(tmp)
            sdev = SDev.invoke(tmp)

            self.output[2 * (i - 1)] = mean
            self.output[2 * (i - 1) + 1] = sdev

    @staticmethod
    def invoke(image: Image, scales: int) -> list[float]:
        return RotationInvariantGaborFeatures().preprocess(image, scales)
