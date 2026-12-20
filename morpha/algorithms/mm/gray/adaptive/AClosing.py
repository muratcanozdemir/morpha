"""Adaptive dilation followed by adaptive erosion."""

from __future__ import annotations

from ....._validate import requireSEGrid
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from .ADilation import ADilation
from .AErosion import AErosion


class AClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: list[list[FlatSE]] | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        requireSEGrid(self.se, self.input)
        self.output = ADilation.invoke(self.input, self.se)
        self.output = AErosion.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: Image, se: list[list[FlatSE]]) -> Image:
        return AClosing().preprocess(image, se)
