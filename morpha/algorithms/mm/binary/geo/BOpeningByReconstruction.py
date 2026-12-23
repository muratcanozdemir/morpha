"""Opening by reconstruction: an erosion by ``se``, then a reconstruction by dilation under the
input, which restores the whole of every component that the erosion did not remove.
"""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ..BErosion import BErosion
from .BReconstructionByDilation import BReconstructionByDilation


class BOpeningByReconstruction(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = BErosion.invoke(self.input, self.se)

        self.output = BReconstructionByDilation.invoke(marker, FlatSE.square(3), self.input)

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return BOpeningByReconstruction().preprocess(image, se)
