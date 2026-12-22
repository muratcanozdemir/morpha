"""Erosion followed by reconstruction by dilation."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ..GErosion import GErosion
from .FastGrayReconstruction import CONNECTIVITY8, FastGrayReconstruction


class GOpeningByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = GErosion.invoke(self.input, self.se)

        self.output = FastGrayReconstruction.invoke(marker, self.input, CONNECTIVITY8, False)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GOpeningByReconstruction().preprocess(image, se)
