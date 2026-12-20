"""As ``GMaxTreeNonIncrAttrClosing``, with the tree built on one channel."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from ....point.Inversion import Inversion
from .attribute.Attribute import Attribute
from .GMaxTreeNonIncrMultiAttrOpening import GMaxTreeNonIncrMultiAttrOpening


class GMaxTreeNonIncrMultiAttrClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.channel: int | None = None
        self.crit: Attribute | None = None
        self.output: Image | None = None
        self.inputFields = "input, channel, crit"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Inversion.invoke(
            GMaxTreeNonIncrMultiAttrOpening.invoke(
                Inversion.invoke(self.input), self.channel, self.crit
            )
        )

    @staticmethod
    def invoke(image: Image, channel: int, c: Attribute) -> Image:
        return GMaxTreeNonIncrMultiAttrClosing().preprocess(image, channel, c)
