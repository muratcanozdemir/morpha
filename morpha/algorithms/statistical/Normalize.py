"""Shift and scale a mono-channel image to a given mean and standard deviation."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class Normalize(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: DoubleImage | None = None
        self.input: Image | None = None
        self.mean: float | None = None
        self.sdev: float | None = None
        self.inputFields = "input, mean, sdev"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        self.output = DoubleImage(self.input, True)
        values = self.input.getDoubleArray()
        deviation = float(values.std())
        scale = self.sdev / deviation if deviation > 0.0 else 0.0
        self.output.setDoubleArray((values - values.mean()) * scale + self.mean)

    @staticmethod
    def invoke(img: Image, mean: float, sdev: float) -> DoubleImage:
        return Normalize().preprocess(img, mean, sdev)
