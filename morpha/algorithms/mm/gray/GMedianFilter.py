"""Median filter over a structuring element; image borders are replicated."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from .GRankFilter import GRankFilter


class GMedianFilter(Algorithm):
    """Each channel's median over the structuring element around each pixel, the
    upper of the two middle values where it has an even number of pixels.
    ``GRankFilter`` takes any other rank. ``GMedianImage`` is something else: the
    morphological median of two images."""

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = GRankFilter.invoke(self.input, self.se, len(self.se.getCoords()) // 2)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GMedianFilter().preprocess(image, se)
