"""Add zero-mean Gaussian noise, clipped to [0, 1]."""

from __future__ import annotations

import math
import random

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class Gaussian(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.deviation: float = UNSET
        self.inputFields = "input, deviation"
        self.outputFields = "output"

    def execute(self) -> None:
        if not 0.0 <= self.deviation < math.inf:
            raise GlobalException("deviation must be a finite number, at least 0")
        self.output = self.input.newInstance(True)
        for i in range(self.output.getSize()):
            p = self.output.getDouble(i)
            p += self.deviation * random.gauss(0.0, 1.0)
            p = max(0.0, min(p, 1.0))
            self.output.setDouble(i, p)

    @staticmethod
    def invoke(image: AnyImage, deviation: float) -> AnyImage:
        return Gaussian().preprocess(image, deviation)
