"""Erode, then reconstruct by dilation under the original image, via the fast FIFO-based
``MFastReconstruction``.
"""

from __future__ import annotations

import traceback

from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from .....util.se import FlatSE
from ..MErosion import MErosion
from .MFastReconstruction import CONNEXITY8, MFastReconstruction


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

        self.output = MFastReconstruction.invoke(marker, self.input, CONNEXITY8, False, self.or_)

    @staticmethod
    def invoke(image: Image, se: FlatSE, or_: AlgebraicOrdering) -> Image | None:
        try:
            return MOpeningByReconstruction().preprocess(image, se, or_)
        except GlobalException:
            traceback.print_exc()
        return None
