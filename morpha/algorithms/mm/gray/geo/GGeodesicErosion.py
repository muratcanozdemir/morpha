"""One erosion step limited by a mask."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Maximum import Maximum
from ..GErosion import GErosion


class GGeodesicErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "inputImage,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Maximum.invoke(GErosion.invoke(self.inputImage, self.se), self.mask)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage) -> AnyImage:
        return GGeodesicErosion().preprocess(image, se, mask)
