"""One geodesic erosion: the erosion by ``se``, united with the mask read as binary."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Maximum import Maximum
from ..BErosion import BErosion


class BGeodesicErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        # The mask is read as binary, like the input: a grey one would leave grey values.
        mask = self.mask.newInstance(False)
        mask.setBooleanArray(self.mask.getBooleanArray())
        self.output = Maximum.invoke(BErosion.invoke(self.input, self.se), mask)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage) -> AnyImage:
        return BGeodesicErosion().preprocess(image, se, mask)
