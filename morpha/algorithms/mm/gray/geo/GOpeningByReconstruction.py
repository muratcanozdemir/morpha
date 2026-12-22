"""Erosion followed by reconstruction by dilation."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ..GErosion import GErosion
from .FastGrayReconstruction import CONNECTIVITY8, FastGrayReconstruction


class GOpeningByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = GErosion.invoke(self.input, self.se)

        self.output = FastGrayReconstruction.invoke(marker, self.input, CONNECTIVITY8, False)

    @staticmethod
    def invoke(image: Image, se: FlatSE) -> Image:
        return GOpeningByReconstruction().preprocess(image, se)
