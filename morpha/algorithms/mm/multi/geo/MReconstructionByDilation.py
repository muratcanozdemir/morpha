"""Geodesic dilation repeated until stable."""

from __future__ import annotations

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
        self.input: Image | None = None
        self.mask: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.or_: AlgebraicOrdering | None = None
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
    def invoke(image: Image, se: FlatSE, mask: Image, or_: AlgebraicOrdering) -> Image:
        return MReconstructionByDilation().preprocess(image, se, mask, or_)
