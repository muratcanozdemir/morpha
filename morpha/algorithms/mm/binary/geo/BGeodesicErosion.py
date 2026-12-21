from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Maximum import Maximum
from ..BErosion import BErosion


class BGeodesicErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.mask: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "input,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        # The mask is read as binary, like the input: a grey one would leave grey values.
        mask = self.mask.newInstance(False)
        mask.setBooleanArray(self.mask.getBooleanArray())
        self.output = Maximum.invoke(BErosion.invoke(self.input, self.se), mask)

    @staticmethod
    def invoke(image: Image, se: FlatSE, mask: Image) -> Image:
        return BGeodesicErosion().preprocess(image, se, mask)
