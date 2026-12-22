"""Draw a histogram as a bar chart (bars are ``True`` pixels)."""

from __future__ import annotations

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...BooleanImage import BooleanImage
from ...Image import Image


class Histogram2Image(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.histo: list[float] = UNSET
        self.inputFields = "histo"
        self.outputFields = "output"

    def execute(self) -> None:
        if len(self.histo) == 0 or len(self.histo) % 256:
            raise GlobalException("Expected 256 bins per channel")
        cdim = len(self.histo) // 256
        height = 256

        self.output = BooleanImage(256, height, cdim)
        self.output.fill(True)
        for c in range(cdim):
            maximum = 0.0
            for i in range(256):
                if self.histo[c * 256 + i] > maximum:
                    maximum = self.histo[c * 256 + i]

            if maximum == 0.0:
                continue

            for x in range(self.output.getXDim()):
                p = height * self.histo[c * 256 + x] / maximum
                y = 0
                while y < height - p:
                    self.output.setXYCBoolean(x, y, c, False)
                    y += 1

    @staticmethod
    def invoke(histo: list[float]) -> Image:
        return Histogram2Image().preprocess(histo)
