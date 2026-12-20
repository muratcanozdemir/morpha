"""|dilation - erosion|."""

from __future__ import annotations

from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.AbsSubtraction import AbsSubtraction
from .BDilation import BDilation
from .BErosion import BErosion


class BGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = AbsSubtraction.invoke(
            BDilation.invoke(self.input, self.se), BErosion.invoke(self.input, self.se)
        )

    @staticmethod
    def invoke(image: Image, se: FlatSE) -> Image:
        return BGradient().preprocess(image, se)
