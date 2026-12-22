"""Threshold at Otsu's level.

References:

- Otsu (1979), https://doi.org/10.1109/TSMC.1979.4310076
"""

from __future__ import annotations

from ..._validate import grayLevels
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...Image import Image
from .Otsu import Otsu


class OtsuThreshold(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.output: BooleanImage | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        level = Otsu.invoke(self.input, self.levels)
        self.output = BooleanImage(self.input, False)
        self.output.setBooleanArray(grayLevels(self.input, self.levels) >= level)

    @staticmethod
    def invoke(image: Image, levels: int = 256) -> BooleanImage:
        algorithm = OtsuThreshold()
        algorithm.levels = levels
        return algorithm.preprocess(image)
