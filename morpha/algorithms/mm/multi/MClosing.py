"""Dilation followed by erosion."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.ordering import Ordering
from ....util.se import FlatSE
from .MDilation import MDilation
from .MErosion import MErosion


class MClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.or_: Ordering = UNSET
        self.inputFields = "input,se,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = MDilation.invoke(self.input, self.se, self.or_)
        self.output = MErosion.invoke(self.output, self.se, self.or_)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, or_: Ordering) -> AnyImage:
        return MClosing().preprocess(image, se, or_)
