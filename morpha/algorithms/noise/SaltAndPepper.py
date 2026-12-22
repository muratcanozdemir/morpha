"""Salt-and-pepper noise: each value is replaced by 0 or 1 with the given probability."""

from __future__ import annotations

import random

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class SaltAndPepper(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.probability: float = UNSET
        self.inputFields = "input, probability"
        self.outputFields = "output"

    def execute(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise GlobalException("probability must be in [0, 1]")
        self.output = self.input.newInstance(True)
        for i in range(self.output.getSize()):
            if random.random() < self.probability:
                if random.random() < 0.5:
                    self.output.setDouble(i, 1.0)
                else:
                    self.output.setDouble(i, 0.0)

    @staticmethod
    def invoke(image: AnyImage, probability: float) -> AnyImage:
        return SaltAndPepper().preprocess(image, probability)
