"""Adaptive erosion followed by adaptive dilation."""

from __future__ import annotations

from ....._validate import requireSEGrid
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from .ADilation import ADilation
from .AErosion import AErosion


class AOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: list[list[FlatSE]] | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        requireSEGrid(self.se, self.input)
        self.output = AErosion.invoke(self.input, self.se)
        self.output = ADilation.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: Image, se: list[list[FlatSE]]) -> Image:
        return AOpening().preprocess(image, se)
