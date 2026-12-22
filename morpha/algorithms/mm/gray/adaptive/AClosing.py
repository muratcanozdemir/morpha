"""Adaptive dilation followed by adaptive erosion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireSEGrid
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from .ADilation import ADilation
from .AErosion import AErosion


class AClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: list[list[FlatSE]] = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        requireSEGrid(self.se, self.input)
        self.output = ADilation.invoke(self.input, self.se)
        self.output = AErosion.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: AnyImage, se: list[list[FlatSE]]) -> AnyImage:
        return AClosing().preprocess(image, se)
