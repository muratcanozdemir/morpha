"""One erosion step limited by a mask."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ....arithmetic.VectorialMaximum import VectorialMaximum
from ..MErosion import MErosion


class MGeodesicErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.or_: AlgebraicOrdering = UNSET
        self.inputFields = "inputImage,se,mask,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = VectorialMaximum.invoke(
            MErosion.invoke(self.inputImage, self.se, self.or_), self.mask, self.or_
        )

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage, or_: AlgebraicOrdering) -> AnyImage:
        return MGeodesicErosion().preprocess(image, se, mask, or_)
