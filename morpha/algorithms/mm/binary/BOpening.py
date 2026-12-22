"""Erosion then dilation."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from .BDilation import BDilation
from .BErosion import BErosion


class BOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = BErosion.invoke(self.input, self.se)
        self.output = BDilation.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return BOpening().preprocess(image, se)
