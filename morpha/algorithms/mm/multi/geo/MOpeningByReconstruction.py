"""Erosion followed by reconstruction by dilation."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ..MErosion import MErosion
from .MFastReconstruction import CONNECTIVITY8, MFastReconstruction


class MOpeningByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.or_: AlgebraicOrdering | None = None
        self.inputFields = "input,se,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = MErosion.invoke(self.input, self.se, self.or_)

        self.output = MFastReconstruction.invoke(marker, self.input, CONNECTIVITY8, False, self.or_)

    @staticmethod
    def invoke(image: Image, se: FlatSE, or_: AlgebraicOrdering) -> Image:
        return MOpeningByReconstruction().preprocess(image, se, or_)
