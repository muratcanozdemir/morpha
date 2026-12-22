"""Blend of the luminance and hue gradients of an HSY image, weighted by the saturation of the
centre pixel.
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


class MSaturationWeightedColorGradient(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if self.input.getCDim() < 3:
            raise GlobalException("Only HSY color images are supported")

        self.output = ByteImage(self.xdim, self.ydim, 1)
        self._executeGeneral()

    def _executeGeneral(self) -> None:
        inputArr = self.input.getDoubleArray().reshape(self.ydim, self.xdim, self.input.getCDim())
        centralHue = inputArr[:, :, 0]
        centralSaturation = inputArr[:, :, 1]
        centralLuminance = inputArr[:, :, 2]
        neighborLumFull = centralLuminance
        neighborHueFull = centralHue

        maxLumDist = np.zeros((self.ydim, self.xdim), dtype=np.float64)
        maxHueDist = np.zeros((self.ydim, self.xdim), dtype=np.float64)
        maxDist = np.zeros((self.ydim, self.xdim), dtype=np.float64)

        with np.errstate(over="ignore", invalid="ignore"):
            for p in self.se.getCoords():
                px, py = -p.x, -p.y  # the neighbours x + p, as MErosion takes
                dy0, dy1 = max(0, py), min(self.ydim, py + self.ydim)
                dx0, dx1 = max(0, px), min(self.xdim, px + self.xdim)
                if dy1 <= dy0 or dx1 <= dx0:
                    continue
                sy0, sy1 = dy0 - py, dy1 - py
                sx0, sx1 = dx0 - px, dx1 - px

                cl = centralLuminance[dy0:dy1, dx0:dx1]
                cs = centralSaturation[dy0:dy1, dx0:dx1]
                ch = centralHue[dy0:dy1, dx0:dx1]
                nl = neighborLumFull[sy0:sy1, sx0:sx1]
                nh = neighborHueFull[sy0:sy1, sx0:sx1]

                lumCandidate = np.abs(cl - nl)
                mld = maxLumDist[dy0:dy1, dx0:dx1]
                mld = np.where(lumCandidate > mld, lumCandidate, mld)

                a = np.abs(nh - ch)
                hueDistVal = np.where(a <= 0.5, a, 1.0 - a)
                hueCandidate = hueDistVal * 2.0
                mhd = maxHueDist[dy0:dy1, dx0:dx1]
                mhd = np.where(hueCandidate > mhd, hueCandidate, mhd)

                combined = mld * (1.0 - cs) + mhd * cs
                md = maxDist[dy0:dy1, dx0:dx1]
                md = np.where(combined > md, combined, md)

                maxLumDist[dy0:dy1, dx0:dx1] = mld
                maxHueDist[dy0:dy1, dx0:dx1] = mhd
                maxDist[dy0:dy1, dx0:dx1] = md

        self.output.setDoubleArray(maxDist.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE) -> AnyImage:
        return MSaturationWeightedColorGradient().preprocess(image, se)
