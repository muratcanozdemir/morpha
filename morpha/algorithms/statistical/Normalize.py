"""Shift and scale a mono-channel image to a given mean and standard deviation."""

from __future__ import annotations

import numpy as np
from typing import overload
from ..._validate import requireAtLeast
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class Normalize(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: DoubleImage = UNSET
        self.input: Image = UNSET
        self.mean: float = UNSET
        self.sdev: float = UNSET
        self.inputFields = "input, mean, sdev"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        requireAtLeast("sdev", self.sdev, 0)
        self.output = DoubleImage(self.input, True)
        values = self.input.getDoubleArray()
        deviation = float(values.std())
        scale = self.sdev / deviation if deviation > 0.0 else 0.0
        self.output.setDoubleArray((values - values.mean()) * scale + self.mean)

    @overload
    @staticmethod
    def invoke(img: Image, mean: float, sdev: float) -> DoubleImage: ...
    @overload
    @staticmethod
    def invoke(img: np.ndarray, mean: float, sdev: float) -> np.ndarray: ...
    @staticmethod
    def invoke(img: Image | np.ndarray, mean: float, sdev: float) -> DoubleImage | np.ndarray:
        return Normalize().preprocess(img, mean, sdev)
