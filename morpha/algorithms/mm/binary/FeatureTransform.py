"""Distance from each background pixel to the nearest foreground pixel, in steps of the chessboard
(``CHESSBOARD``) or city-block (``CITYBLOCK``) metric, as a byte that saturates at 255. Foreground
pixels are 0, as is a channel with no foreground.
"""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....ByteImage import ByteImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from .BDilation import BDilation

CHESSBOARD = 0
CITYBLOCK = 1


class FeatureTransform(Algorithm):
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
        cdim = self.output.getCDim()
        out = np.zeros((self.output.getYDim(), self.output.getXDim(), cdim), dtype=np.int64)
        for c in range(cdim):
            tmp = self.input.getChannel(c)
            previous = tmp.getBooleanArray()
            i = 1
            while True:
                tmp = BDilation.invoke(tmp, se)
                grown = tmp.getBooleanArray()
                new = grown & ~previous
                # Nothing new: the channel is full, or has no foreground at all.
                if not new.any():
                    break
                out[:, :, c][new.reshape(out.shape[:2])] = min(i, 255)
                previous = grown
                i += 1
        self.output.setByteArray(out.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, distance: int) -> AnyImage:
        return FeatureTransform().preprocess(image, distance)
