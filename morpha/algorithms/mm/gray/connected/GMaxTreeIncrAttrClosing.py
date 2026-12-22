"""Attribute closing for an increasing criterion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from ....point.Inversion import Inversion
from .attribute.Attribute import Attribute
from .GMaxTreeIncrAttrOpening import GMaxTreeIncrAttrOpening


class GMaxTreeIncrAttrClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.crit: Attribute = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, crit"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Inversion.invoke(
            GMaxTreeIncrAttrOpening.invoke(Inversion.invoke(self.input), self.crit)
        )

    @staticmethod
    def invoke(image: AnyImage, c: Attribute) -> AnyImage:
        return GMaxTreeIncrAttrClosing().preprocess(image, c)
