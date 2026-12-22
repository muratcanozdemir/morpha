"""|input - erosion|.

Unlike ``GInternGradient``, this one carries its own ``flag`` field and
forwards it to the 3-arg ``BErosion.invoke``, so the border-handling choice
made by the caller of ``BInternGradient`` propagates through to the erosion.
"""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.AbsSubtraction import AbsSubtraction
from .BErosion import BErosion


class BInternGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.flag: bool = UNSET
        self.inputFields = "input, se, flag"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = AbsSubtraction.invoke(
            self.input, BErosion.invoke(self.input, self.se, self.flag)
        )

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, flag: bool = True) -> AnyImage:
        return BInternGradient().preprocess(image, se, flag)
