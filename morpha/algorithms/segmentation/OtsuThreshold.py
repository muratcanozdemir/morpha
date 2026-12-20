"""Threshold at Otsu's level.

References:

- Otsu (1979), https://doi.org/10.1109/TSMC.1979.4310076
"""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...DoubleImage import DoubleImage
from ...Image import Image
from .Otsu import Otsu
from .Threshold import Threshold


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
        step = DoubleImage.byteToDouble if self.levels == 256 else 1.0 / (self.levels - 1)
        threshold = level * step
        self.output = Threshold.invoke(self.input, threshold)

    @staticmethod
    def invoke(image: Image, levels: int = 256) -> BooleanImage:
        algorithm = OtsuThreshold()
        algorithm.levels = levels
        return algorithm.preprocess(image)
