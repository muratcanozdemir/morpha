"""One dilation step limited by a mask."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Minimum import Minimum
from ..GDilation import GDilation


class GGeodesicDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image | None = None
        self.mask: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "inputImage,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Minimum.invoke(GDilation.invoke(self.inputImage, self.se), self.mask)

    @staticmethod
    def invoke(image: Image, se: FlatSE, mask: Image) -> Image:
        return GGeodesicDilation().preprocess(image, se, mask)
