"""Mean of open-close and close-open."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.ordering import Ordering
from ....util.se import FlatSE
from .MClosing import MClosing
from .MOpening import MOpening


class MOCCO(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.or_: Ordering = UNSET
        self.inputFields = "input,se,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        tmp1 = MOpening.invoke(self.input, self.se, self.or_)
        tmp1 = MClosing.invoke(tmp1, self.se, self.or_)

        self.output = MClosing.invoke(self.input, self.se, self.or_)
        self.output = MOpening.invoke(self.output, self.se, self.or_)

        p1 = tmp1.getDoubleArray()
        p2 = self.output.getDoubleArray()
        self.output.setDoubleArray((p1 + p2) / 2.0)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, or_: Ordering) -> AnyImage:
        return MOCCO().preprocess(image, se, or_)
