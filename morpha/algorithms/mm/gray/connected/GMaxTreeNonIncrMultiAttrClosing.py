"""As ``GMaxTreeNonIncrAttrClosing``, with the tree built on one channel."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from ....point.Inversion import Inversion
from .attribute.Attribute import Attribute
from .GMaxTreeNonIncrMultiAttrOpening import GMaxTreeNonIncrMultiAttrOpening


class GMaxTreeNonIncrMultiAttrClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.channel: int = UNSET
        self.crit: Attribute = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, channel, crit"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Inversion.invoke(
            GMaxTreeNonIncrMultiAttrOpening.invoke(
                Inversion.invoke(self.input), self.channel, self.crit
            )
        )

    @staticmethod
    def invoke(image: AnyImage, channel: int, c: Attribute) -> AnyImage:
        return GMaxTreeNonIncrMultiAttrClosing().preprocess(image, channel, c)
