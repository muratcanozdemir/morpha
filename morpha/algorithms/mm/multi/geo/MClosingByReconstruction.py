"""Dilation followed by reconstruction by erosion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ..MDilation import MDilation
from .MFastReconstruction import CONNECTIVITY8, MFastReconstruction


class MClosingByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.or_: AlgebraicOrdering = UNSET
        self.inputFields = "input,se,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = MDilation.invoke(self.input, self.se, self.or_)

        self.output = MFastReconstruction.invoke(marker, self.input, CONNECTIVITY8, True, self.or_)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, or_: AlgebraicOrdering) -> AnyImage:
        return MClosingByReconstruction().preprocess(image, se, or_)
