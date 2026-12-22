"""Morphological Laplacian: ``|external gradient - internal gradient|``."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.AbsSubtraction import AbsSubtraction
from .GExternGradient import GExternGradient
from .GInternGradient import GInternGradient


class GLaplacian(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        externGrad = GExternGradient.invoke(self.input, self.se)
        internGrad = GInternGradient.invoke(self.input, self.se)

        self.output = AbsSubtraction.invoke(externGrad, internGrad)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GLaplacian().preprocess(image, se)
