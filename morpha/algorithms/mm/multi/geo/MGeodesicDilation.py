"""One dilation step limited by a mask."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ....arithmetic.VectorialMinimum import VectorialMinimum
from ..MDilation import MDilation


class MGeodesicDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.or_: AlgebraicOrdering = UNSET
        self.inputFields = "input,se,mask,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = VectorialMinimum.invoke(
            MDilation.invoke(self.input, self.se, self.or_), self.mask, self.or_
        )

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage, or_: AlgebraicOrdering) -> AnyImage:
        return MGeodesicDilation().preprocess(image, se, mask, or_)
