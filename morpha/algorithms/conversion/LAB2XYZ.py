"""CIE L*a*b* to CIE XYZ (D65 white)."""

from __future__ import annotations

import numpy as np

from ..._numerics import det_pow, det_pow_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image

_DELTA = 0.2068965517241379
_DELTA_OFFSET = 0.1379310344827586


class LAB2XYZ(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.output: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input, False)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus LAB image")

        # Elementwise per-channel formula, each branch selected only by that pixel's own value
        # -- vectorizes losslessly. ``x**3.0`` (an integer-valued exponent) stays real for a
        # negative base under numpy too, so no errstate guard is needed (unlike XYZ2LAB's
        # non-integer cube root).
        lab = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

        Xn, Yn, Zn = 0.95047, 1.0, 1.08883
        delta = _DELTA

        fy = (L + 16.0) / 116.0
        fx = fy + A / 500.0
        fz = fy - B / 200.0

        xyz = np.empty((ydim, xdim, cdim), dtype=np.float64)
        xyz[:, :, 1] = np.where(
            fy > delta, Yn * det_pow_arr(fy, 3.0), (fy - _DELTA_OFFSET) * 3.0 * delta * delta * Yn
        )
        xyz[:, :, 0] = np.where(
            fx > delta, Xn * det_pow_arr(fx, 3.0), (fx - _DELTA_OFFSET) * 3.0 * delta * delta * Xn
        )
        xyz[:, :, 2] = np.where(
            fz > delta, Zn * det_pow_arr(fz, 3.0), (fz - _DELTA_OFFSET) * 3.0 * delta * delta * Zn
        )

        self.output.setDoubleArray(xyz.reshape(-1))

    @staticmethod
    def convert(L: float, A: float, B: float) -> list[float]:
        Xn = 0.95047
        Yn = 1.0
        Zn = 1.08883

        delta = _DELTA

        fy = (L + 16.0) / 116.0
        fx = fy + A / 500.0
        fz = fy - B / 200.0

        xyz = [0.0, 0.0, 0.0]
        if fy > delta:
            xyz[1] = Yn * det_pow(fy, 3.0)
        else:
            xyz[1] = (fy - _DELTA_OFFSET) * 3.0 * delta * delta * Yn
        if fx > delta:
            xyz[0] = Xn * det_pow(fx, 3.0)
        else:
            xyz[0] = (fx - _DELTA_OFFSET) * 3.0 * delta * delta * Xn
        if fz > delta:
            xyz[2] = Zn * det_pow(fz, 3.0)
        else:
            xyz[2] = (fz - _DELTA_OFFSET) * 3.0 * delta * delta * Zn

        return xyz

    @staticmethod
    def invoke(image: Image) -> Image:
        return LAB2XYZ().preprocess(image)
