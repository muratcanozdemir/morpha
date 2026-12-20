"""Dilation followed by erosion."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import NonFlatSE
from .GNFDilation import GNFDilation
from .GNFErosion import GNFErosion


class GNFClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: NonFlatSE | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = GNFDilation.invoke(self.input, self.se)
        self.output = GNFErosion.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: Image, se: NonFlatSE) -> Image:
        return GNFClosing().preprocess(image, se)
