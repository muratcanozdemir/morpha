"""Mean of open-close and close-open."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from .GClosing import GClosing
from .GOpening import GOpening


class GOCCO(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        tmp1 = GOpening.invoke(self.input, self.se)
        tmp1 = GClosing.invoke(tmp1, self.se)

        self.output = GClosing.invoke(self.input, self.se)
        self.output = GOpening.invoke(self.output, self.se)

        p1 = tmp1.getDoubleArray()
        p2 = self.output.getDoubleArray()
        self.output.setDoubleArray((p1 + p2) / 2.0)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GOCCO().preprocess(image, se)
