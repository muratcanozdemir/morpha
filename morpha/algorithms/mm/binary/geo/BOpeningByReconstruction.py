from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ..BErosion import BErosion
from .BReconstructionByDilation import BReconstructionByDilation


class BOpeningByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = BErosion.invoke(self.input, self.se)

        self.output = BReconstructionByDilation.invoke(marker, FlatSE.square(3), self.input)

    @staticmethod
    def invoke(image: Image, se: FlatSE) -> Image:
        return BOpeningByReconstruction().preprocess(image, se)
