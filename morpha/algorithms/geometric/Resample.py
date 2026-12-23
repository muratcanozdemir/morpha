"""Resize with nearest-neighbour, bilinear or cubic interpolation."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import trunc_int32, trunc_int32_arr
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class Resample(Algorithm):
    NEAREST_NEIGHBOR = 0
    BILINEAR = 1
    BICUBIC = 2

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.ratioX: float = UNSET
        self.ratioY: float = UNSET
        self.method: int = UNSET
        self.inputFields = "input,ratioX,ratioY,method"
        self.outputFields = "output"

    def execute(self) -> None:
        if not (0.0 < self.ratioX < math.inf and 0.0 < self.ratioY < math.inf):
            raise GlobalException("Invalid ratio value")
        if self.method != 1 and self.method != 0 and self.method != 2:
            raise GlobalException("Invalid interpolation method")

        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()

        # Rounding noise is snapped before truncating: 100 * 0.29 is not quite 29.
        newXdim = trunc_int32(round(xdim * self.ratioX, 9))
        newYdim = trunc_int32(round(ydim * self.ratioY, 9))

        if newXdim < 1 or newYdim < 1:
            raise GlobalException("The ratios leave an empty image")

        self.output = self.input.newInstance(newXdim, newYdim, cdim)

        X = np.arange(newXdim, dtype=np.float64)[None, :]
        Y = np.arange(newYdim, dtype=np.float64)[:, None]
        X = np.broadcast_to(X, (newYdim, newXdim))
        Y = np.broadcast_to(Y, (newYdim, newXdim))

        srcX = X / self.ratioX
        srcY = Y / self.ratioY

        img = self.input.getDoubleArray().reshape(ydim, xdim, cdim)

        if self.method == 0:
            sx = trunc_int32_arr(np.round(srcX, 9))
            sy = trunc_int32_arr(np.round(srcY, 9))
            result = img[sy, sx, :]

        elif self.method == 1:
            left = trunc_int32_arr(np.floor(srcX))
            k = trunc_int32_arr(np.floor(srcY))

            a = srcX - left
            b = srcY - k

            cx0 = left
            cx1 = np.minimum(left + 1, xdim - 1)
            cy0 = k
            cy1 = np.minimum(k + 1, ydim - 1)

            p1 = img[cy0, cx0, :]
            p2 = img[cy0, cx1, :]
            p3 = img[cy1, cx0, :]
            p4 = img[cy1, cx1, :]

            aB = a[:, :, None]
            bB = b[:, :, None]
            result = (
                (1.0 - aB) * (1.0 - bB) * p1
                + aB * (1.0 - bB) * p2
                + (1.0 - aB) * bB * p3
                + aB * bB * p4
            )

        else:
            left = trunc_int32_arr(np.floor(srcX))
            k = trunc_int32_arr(np.floor(srcY))
            dx = srcX - left
            dy = srcY - k
            dx2 = dx * dx
            dx3 = dx2 * dx
            dy2 = dy * dy
            dy3 = dy2 * dy

            cols = [
                np.maximum(left - 1, 0),
                left,
                np.minimum(left + 1, xdim - 1),
                np.minimum(left + 2, xdim - 1),
            ]
            rows = [
                np.maximum(k - 1, 0),
                k,
                np.minimum(k + 1, ydim - 1),
                np.minimum(k + 2, ydim - 1),
            ]

            dxB = dx[:, :, None]
            dx2B = dx2[:, :, None]
            dx3B = dx3[:, :, None]

            cc: list[np.ndarray] = [UNSET] * 4
            for j in range(4):
                n0 = img[rows[j], cols[0], :]
                n1 = img[rows[j], cols[1], :]
                n2 = img[rows[j], cols[2], :]
                n3 = img[rows[j], cols[3], :]
                d0 = n0 - n1
                d2 = n2 - n1
                d3 = n3 - n1
                a0 = n1
                a1 = -0.3333333333333333 * d0 + d2 - 0.1666666666666667 * d3
                a2 = 0.5 * d0 + 0.5 * d2
                a3 = -0.1666666666666667 * d0 - 0.5 * d2 + 0.1666666666666667 * d3
                cc[j] = a0 + a1 * dxB + a2 * dx2B + a3 * dx3B

            dyB = dy[:, :, None]
            dy2B = dy2[:, :, None]
            dy3B = dy3[:, :, None]
            d0 = cc[0] - cc[1]
            d2 = cc[2] - cc[1]
            d3 = cc[3] - cc[1]
            a0 = cc[1]
            a1 = -0.3333333333333333 * d0 + d2 - 0.1666666666666667 * d3
            a2 = 0.5 * d0 + 0.5 * d2
            a3 = -0.1666666666666667 * d0 - 0.5 * d2 + 0.1666666666666667 * d3
            result = a0 + a1 * dyB + a2 * dy2B + a3 * dy3B
            # Cubics overshoot: stay within [0, 1], or within the input's range where
            # that reaches further.
            result = np.clip(
                result,
                np.fmin.reduce(img, axis=None, initial=0.0),
                np.fmax.reduce(img, axis=None, initial=1.0),
            )

        self.output.setDoubleArray(result.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, ratioX: float, ratioY: float, method: int) -> AnyImage:
        return Resample().preprocess(image, ratioX, ratioY, method)
