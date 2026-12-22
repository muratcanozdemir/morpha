"""Attribute closing for an increasing criterion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from ....point.Inversion import Inversion
from .attribute.MultiAttribute import MultiAttribute
from .MMaxTreeIncrAttrOpening import MMaxTreeIncrAttrOpening


class MMaxTreeIncrAttrClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.crit: MultiAttribute = UNSET
        self.output: Image = UNSET
        self.vo: AlgebraicOrdering = UNSET
        self.inputFields = "input, crit, vo"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Inversion.invoke(
            MMaxTreeIncrAttrOpening.invoke(Inversion.invoke(self.input), self.crit, self.vo)
        )

    @staticmethod
    def invoke(image: AnyImage, c: MultiAttribute, vo: AlgebraicOrdering) -> AnyImage:
        return MMaxTreeIncrAttrClosing().preprocess(image, c, vo)
