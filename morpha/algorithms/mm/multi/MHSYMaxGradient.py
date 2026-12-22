"""Maximum of the luminance gradient, the saturation gradient and the saturation-weighted hue
gradient of an HSY image.
"""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ...._numerics import det_exp_arr
from ....Algorithm import Algorithm
from ....ByteImage import ByteImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....util.se import FlatSE
from ..gray.GInternGradient import GInternGradient


class MHSYMaxGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

        self.xdim = 0
        self.ydim = 0
        self._lumGradient: Image = UNSET
        self._satGradient: Image = UNSET

    def execute(self) -> None:
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if self.input.getCDim() < 3:
            raise GlobalException("Only HSY color images are supported")

        self.output = ByteImage(self.xdim, self.ydim, 1)

        self._lumGradient = GInternGradient.invoke(self.input.getChannel(2), self.se)
        self._satGradient = GInternGradient.invoke(self.input.getChannel(1), self.se)
        self._executeGeneral()

    def _executeGeneral(self) -> None:
        # Read channels straight out of self.input's own array (elementwise
        # equal to getXYCDouble by getDoubleArray's contract) rather than via
        # getChannel(c), which round-trips each value through a fresh
        # same-typed image's setDouble/getDouble -- a no-op for a DoubleImage
        # input, but an unnecessary (and, for a quantizing type, unverified)
        # extra encode/decode step to depend on here.
        inputArr = self.input.getDoubleArray().reshape(self.ydim, self.xdim, self.input.getCDim())
        centralHue = inputArr[:, :, 0]
        centralSaturation = inputArr[:, :, 1]
        neighborSatFull = centralSaturation
        neighborHueFull = centralHue

        result = np.zeros((self.ydim, self.xdim), dtype=np.float64)

        with np.errstate(over="ignore", invalid="ignore"):
            for p in self.se.getCoords():
                px, py = -p.x, -p.y  # the neighbours x + p, as MErosion takes
                dy0, dy1 = max(0, py), min(self.ydim, py + self.ydim)
                dx0, dx1 = max(0, px), min(self.xdim, px + self.xdim)
                if dy1 <= dy0 or dx1 <= dx0:
                    continue
                sy0, sy1 = dy0 - py, dy1 - py
                sx0, sx1 = dx0 - px, dx1 - px

                ch = centralHue[dy0:dy1, dx0:dx1]
                cs = centralSaturation[dy0:dy1, dx0:dx1]
                nh = neighborHueFull[sy0:sy1, sx0:sx1]
                ns = neighborSatFull[sy0:sy1, sx0:sx1]

                a = np.abs(nh - ch)
                hueDist = np.where(a <= 0.5, a, 1.0 - a)
                tmp = hueDist * 2.0
                tmp = tmp * (
                    1.0
                    / (
                        (1.0 + det_exp_arr(-10.0 * (ns - 0.35)))
                        * (1.0 + det_exp_arr(-10.0 * (cs - 0.35)))
                    )
                )

                dst = result[dy0:dy1, dx0:dx1]
                result[dy0:dy1, dx0:dx1] = np.where(tmp > dst, tmp, dst)

            lum = self._lumGradient.getDoubleArray().reshape(self.ydim, self.xdim)
            sat = self._satGradient.getDoubleArray().reshape(self.ydim, self.xdim)
            innerMax = np.where(sat > lum, sat, lum)
            outerMax = np.where(innerMax > result, innerMax, result)

        self.output.setDoubleArray(outerMax.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return MHSYMaxGradient().preprocess(image, se)
