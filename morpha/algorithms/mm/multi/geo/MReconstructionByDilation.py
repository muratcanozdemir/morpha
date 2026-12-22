"""Geodesic dilation repeated until stable."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireNoNaN
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ....arithmetic.Equal import Equal
from ....arithmetic.VectorialMinimum import VectorialMinimum
from .MGeodesicDilation import MGeodesicDilation


class MReconstructionByDilation(Algorithm):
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
        requireNoNaN(self.input, self.mask)
        # The first marker must lie on the right side of the mask, as the later ones do.
        self.output = VectorialMinimum.invoke(self.input, self.mask, self.or_)
        while True:
            tmp = self.output
            self.output = MGeodesicDilation.invoke(tmp, self.se, self.mask, self.or_)
            if Equal.invoke(tmp, self.output):
                break

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage, or_: AlgebraicOrdering) -> AnyImage:
        return MReconstructionByDilation().preprocess(image, se, mask, or_)
