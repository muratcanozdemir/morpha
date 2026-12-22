"""Erosion with sub-pixel offsets."""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._numerics import round_half_up
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FloatingFlatSE
from .....util.Tools import Tools


class GFloatingErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FloatingFlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        self.output = self.input.newInstance(False)

        self.xdim = self.output.getXDim()
        self.ydim = self.output.getYDim()
        self.cdim = self.output.getCDim()

        self.se = self.se.reflection()
        self._executeGeneral()

    def _executeGeneral(self) -> None:
        """Minimum over the SE offsets, sampling bilinearly where an offset is not integral."""
        img = self.input.getDoubleArray().reshape(self.ydim, self.xdim, self.cdim)
        result = np.full((self.ydim, self.xdim, self.cdim), np.inf, dtype=np.float64)

        xIdx = np.arange(self.xdim, dtype=np.float64)
        yIdx = np.arange(self.ydim, dtype=np.float64)

        with np.errstate(over="ignore", invalid="ignore"):
            for p in self.se.getCoords():
                px, py = p.x, p.y
                xs = xIdx - px
                ys = yIdx - py
                valid = ((ys >= 0.0) & (ys <= self.ydim - 1))[:, None] & (
                    (xs >= 0.0) & (xs <= self.xdim - 1)
                )[None, :]

                exactX = Tools.cmpr(abs(round_half_up(-px) - (-px)), 0.0) == 0
                exactY = Tools.cmpr(abs(round_half_up(-py) - (-py)), 0.0) == 0

                if exactX and exactY:
                    cx = np.clip(np.floor(xs).astype(np.int64), 0, self.xdim - 1)
                    cy = np.clip(np.floor(ys).astype(np.int64), 0, self.ydim - 1)
                    V = img[cy[:, None], cx[None, :], :]
                else:
                    ll = np.floor(xs)
                    k = np.floor(ys)
                    a = xs - ll
                    b = ys - k
                    cx0 = np.clip(ll.astype(np.int64), 0, self.xdim - 1)
                    cx1 = np.clip(ll.astype(np.int64) + 1, 0, self.xdim - 1)
                    cy0 = np.clip(k.astype(np.int64), 0, self.ydim - 1)
                    cy1 = np.clip(k.astype(np.int64) + 1, 0, self.ydim - 1)
                    p1 = img[cy0[:, None], cx0[None, :], :]
                    p2 = img[cy0[:, None], cx1[None, :], :]
                    p3 = img[cy1[:, None], cx0[None, :], :]
                    p4 = img[cy1[:, None], cx1[None, :], :]
                    aB = a[None, :, None]
                    bB = b[:, None, None]
                    V = (
                        (1.0 - aB) * (1.0 - bB) * p1
                        + aB * (1.0 - bB) * p2
                        + (1.0 - aB) * bB * p3
                        + aB * bB * p4
                    )

                candidate = np.where(valid[:, :, None], V, np.inf)
                result = np.where(candidate < result, candidate, result)

            result = np.where(result < np.inf, result, img)
        self.output.setDoubleArray(result.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, se: FloatingFlatSE) -> AnyImage:
        return GFloatingErosion().preprocess(image, se)
