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
        self.output: BooleanImage | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        threshold = Otsu.invoke(self.input) * DoubleImage.byteToDouble
        self.output = Threshold.invoke(self.input, threshold)

    @staticmethod
    def invoke(image: Image) -> BooleanImage:
        return OtsuThreshold().preprocess(image)
