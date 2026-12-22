"""Attribute closing for a non-increasing criterion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from ....point.Inversion import Inversion
from .attribute.Attribute import Attribute
from .GMaxTreeNonIncrAttrOpening import GMaxTreeNonIncrAttrOpening


class GMaxTreeNonIncrAttrClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.crit: Attribute = UNSET
        self.output: Image = UNSET
        self.filteringStrategy: int = UNSET
        self.inputFields = "input, crit, filteringStrategy"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Inversion.invoke(
            GMaxTreeNonIncrAttrOpening.invoke(
                Inversion.invoke(self.input), self.crit, self.filteringStrategy
            )
        )

    @staticmethod
    def invoke(image: AnyImage, c: Attribute, filteringStrategy: int | None = None) -> AnyImage:
        return GMaxTreeNonIncrAttrClosing().preprocess(image, c, filteringStrategy)
