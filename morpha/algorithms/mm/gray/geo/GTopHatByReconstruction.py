"""``|input - opening by reconstruction|``."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.AbsSubtraction import AbsSubtraction
from .GOpeningByReconstruction import GOpeningByReconstruction


class GTopHatByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = AbsSubtraction.invoke(
            self.input, GOpeningByReconstruction.invoke(self.input, self.se)
        )

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return GTopHatByReconstruction().preprocess(image, se)
