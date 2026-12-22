"""Dilation followed by reconstruction by erosion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ..GDilation import GDilation
from .FastGrayReconstruction import CONNECTIVITY8, FastGrayReconstruction


class GClosingByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = GDilation.invoke(self.input, self.se)

        self.output = FastGrayReconstruction.invoke(marker, self.input, CONNECTIVITY8, True)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GClosingByReconstruction().preprocess(image, se)
