"""Distance from each foreground pixel to the background, in steps of the chessboard
(``CHESSBOARD``) or city-block (``CITYBLOCK``) metric, as a byte that saturates at 255. Pixels
outside the image count as background. Each channel is measured on its own.
"""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....ByteImage import ByteImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from ...arithmetic.Subtraction import Subtraction
from .BErosion import BErosion

CHESSBOARD = 0
CITYBLOCK = 1


class DistanceTransform(Algorithm):
    CHESSBOARD = CHESSBOARD
    CITYBLOCK = CITYBLOCK

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.distance: int = UNSET
        self.inputFields = "input,distance"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.distance == CHESSBOARD:
            se = FlatSE.square(3)
        elif self.distance == CITYBLOCK:
            se = FlatSE.cross(3)
        else:
            raise GlobalException("Unsupported distance type, quitting")

        self.output = ByteImage(self.input, False)
        self.output.fill(0)

        cdim = self.output.getCDim()
        xdim = self.output.getXDim()
        ydim = self.output.getYDim()
        # Erode until nothing is left; the pixels removed by the i-th erosion are at distance i.
        outArr = self.output.getByteArray().reshape(ydim, xdim, cdim)
        for c in range(cdim):
            tmp = self.input.getChannel(c)
            i = 1
            while not tmp.isEmpty(0):
                tmp2 = tmp

                tmp = BErosion.invoke(tmp, se, False)

                diff = Subtraction.invoke(tmp2, tmp)
                diffMask = diff.getBooleanArray().reshape(ydim, xdim)
                outArr[diffMask, c] = min(i, 255)
                i += 1
        self.output.setByteArray(outArr.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, distance: int) -> AnyImage:
        return DistanceTransform().preprocess(image, distance)
