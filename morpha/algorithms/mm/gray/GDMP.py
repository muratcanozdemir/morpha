"""Differential morphological profile by reconstruction. The output lists ``size`` closing
differences followed by ``size`` opening differences.
"""

from __future__ import annotations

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
        self.output: list[Image | None] | None = None
        self.input: Image | None = None
        self.size: int | None = None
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

    @staticmethod
    def invoke(image: Image, size: int) -> list[Image | None]:
        return GDMP().preprocess(image, size)
