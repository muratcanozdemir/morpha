"""Adaptive erosion followed by adaptive dilation."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireSEGrid
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from .ADilation import ADilation
from .AErosion import AErosion


class AOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: list[list[FlatSE]] = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        requireSEGrid(self.se, self.input)
        self.output = AErosion.invoke(self.input, self.se)
        self.output = ADilation.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: AnyImage, se: list[list[FlatSE]]) -> AnyImage:
        return AOpening().preprocess(image, se)
