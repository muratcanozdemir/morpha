"""Erosion followed by dilation."""

from __future__ import annotations

from ....Algorithm import Algorithm
from ....Image import Image
from ....util.ordering import Ordering
from ....util.se import FlatSE
from .MDilation import MDilation
from .MErosion import MErosion


class MOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.se: FlatSE | None = None
        self.or_: Ordering | None = None
        self.inputFields = "input,se,or_"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = MErosion.invoke(self.input, self.se, self.or_)
        self.output = MDilation.invoke(self.output, self.se, self.or_)

    @staticmethod
    def invoke(image: Image, se: FlatSE, or_: Ordering) -> Image:
        return MOpening().preprocess(image, se, or_)
