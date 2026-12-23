"""Closing by reconstruction: a dilation by ``se``, then a reconstruction by erosion over the input,
the dual of the opening by reconstruction.
"""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ..BDilation import BDilation
from .BReconstructionByErosion import BReconstructionByErosion


class BClosingByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = BDilation.invoke(self.input, self.se)

        self.output = BReconstructionByErosion.invoke(marker, FlatSE.square(3), self.input)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return BClosingByReconstruction().preprocess(image, se)
