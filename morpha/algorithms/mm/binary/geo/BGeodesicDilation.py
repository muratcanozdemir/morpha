from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Minimum import Minimum
from ..BDilation import BDilation


class BGeodesicDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.mask: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "input,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Minimum.invoke(BDilation.invoke(self.input, self.se), self.mask)

    @staticmethod
    def invoke(image: Image, se: FlatSE, mask: Image) -> Image:
        return BGeodesicDilation().preprocess(image, se, mask)
