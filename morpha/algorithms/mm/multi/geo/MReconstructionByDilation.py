"""Geodesic dilation repeated until stable."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireNoNaN
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ....arithmetic.VectorialMaximum import VectorialMaximum
from ....arithmetic.VectorialMinimum import VectorialMinimum
from ..._iterate import untilStable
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
        # Each step keeps the pixel unless a sample lies strictly beyond it, so that an element
        # without its centre ends too.
        self.output = untilStable(
            self.output,
            lambda image: VectorialMaximum.invoke(
                MGeodesicDilation.invoke(image, self.se, self.mask, self.or_),
                image,
                self.or_,
            ),
        )

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage, or_: AlgebraicOrdering) -> AnyImage:
        return MReconstructionByDilation().preprocess(image, se, mask, or_)
