from __future__ import annotations

from .....Algorithm import Algorithm
from .....BooleanImage import BooleanImage
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Subtraction import Subtraction
from .BReconstructionByDilation import BReconstructionByDilation


class BClearBorderObjects(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.output: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        marker = BooleanImage(self.input, False)

        xdim = marker.getXDim()
        ydim = marker.getYDim()
        cdim = marker.getCDim()
        for c in range(cdim):
            for x in range(xdim):
                for y in range(ydim):
                    if x == 0 or y == 0 or x == xdim - 1 or y == ydim - 1:
                        marker.setXYCBoolean(x, y, c, self.input.getXYCBoolean(x, y, c))
                    else:
                        marker.setXYCBoolean(x, y, c, False)

        self.output = BReconstructionByDilation.invoke(marker, FlatSE.square(3), self.input)

        self.output = Subtraction.invoke(self.input, self.output)

    @staticmethod
    def invoke(image: Image) -> Image:
        return BClearBorderObjects().preprocess(image)
