"""Erosion followed by dilation."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from .GDilation import GDilation
from .GErosion import GErosion


class GOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = GErosion.invoke(self.input, self.se)
        self.output = GDilation.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GOpening().preprocess(image, se)
