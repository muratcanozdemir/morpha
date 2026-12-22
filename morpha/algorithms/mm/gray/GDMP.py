"""Differential morphological profile by reconstruction. The output lists ``size`` closing
differences followed by ``size`` opening differences.
"""

from __future__ import annotations

import numpy as np
from typing import overload
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.AbsSubtraction import AbsSubtraction
from .GDilation import GDilation
from .geo.FastGrayReconstruction import CONNECTIVITY8, FastGrayReconstruction
from .GErosion import GErosion


class GDMP(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[Image | None] = UNSET
        self.input: Image = UNSET
        self.size: int = UNSET
        self.inputFields = "input,size"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.size <= 0:
            raise GlobalException("Invalid DMP size, must be > 0")

        self.output = [None] * (self.size * 2)

        se = FlatSE.cross(3)

        marker = self.input.newInstance(True)
        previous = self.input
        for i in range(self.size):
            marker = GErosion.invoke(marker, se)

            current = FastGrayReconstruction.invoke(marker, self.input, CONNECTIVITY8, False)

            self.output[self.size + i] = AbsSubtraction.invoke(previous, current)

            previous = current

        marker = self.input.newInstance(True)
        previous = self.input
        for i in range(self.size):
            marker = GDilation.invoke(marker, se)

            current = FastGrayReconstruction.invoke(marker, self.input, CONNECTIVITY8, True)

            self.output[i] = AbsSubtraction.invoke(previous, current)

            previous = current

    @overload
    @staticmethod
    def invoke(image: Image, size: int) -> list[Image | None]: ...
    @overload
    @staticmethod
    def invoke(image: np.ndarray, size: int) -> list[np.ndarray | None]: ...
    @staticmethod
    def invoke(
        image: Image | np.ndarray, size: int
    ) -> list[Image | None] | list[np.ndarray | None]:
        return GDMP().preprocess(image, size)
