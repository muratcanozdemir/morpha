"""CIE XYZ to CIE L*a*b* (D65 white)."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_pow, det_pow_arr, round_half_up_arr, trunc_int32_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated

_THRESHOLD = 0.008856
_SLOPE = 903.3


class XYZ2LAB(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = DoubleImage(self.input, False)

        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a color image")

        # The cube root is only valid above ``_THRESHOLD``, but np.where evaluates both branches, so
        # the invalid-value warning of the discarded one is silenced.
        xyz = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        x_, y_, z_ = xyz[:, :, 0], xyz[:, :, 1], xyz[:, :, 2]

        Xn, Yn, Zn = 0.95047, 1.0, 1.08883
        Xfrac, Yfrac, Zfrac = x_ / Xn, y_ / Yn, z_ / Zn

        with np.errstate(invalid="ignore"):
            Xfrac = np.where(
                Xfrac > _THRESHOLD,
                det_pow_arr(Xfrac, 1.0 / 3.0),
                (_SLOPE * Xfrac + 16.0) / 116.0,
            )
            Yfrac = np.where(
                Yfrac > _THRESHOLD,
                det_pow_arr(Yfrac, 1.0 / 3.0),
                (_SLOPE * Yfrac + 16.0) / 116.0,
            )
            Zfrac = np.where(
                Zfrac > _THRESHOLD,
                det_pow_arr(Zfrac, 1.0 / 3.0),
                (_SLOPE * Zfrac + 16.0) / 116.0,
            )

        lab = np.empty((ydim, xdim, cdim), dtype=np.float64)
        lab[:, :, 0] = 116.0 * Yfrac - 16.0
        lab[:, :, 1] = 500.0 * (Xfrac - Yfrac)
        lab[:, :, 2] = 200.0 * (Yfrac - Zfrac)

        self.output.setDoubleArray(lab.reshape(-1))

    @staticmethod
    def convert(x: float, y: float, z: float) -> list[float]:
        Xn = 0.95047
        Yn = 1.0
        Zn = 1.08883

        Xfrac = x / Xn
        Yfrac = y / Yn
        Zfrac = z / Zn
        if Xfrac > _THRESHOLD:
            Xfrac = det_pow(Xfrac, 1.0 / 3.0)
        else:
            Xfrac = (_SLOPE * Xfrac + 16.0) / 116.0
        if Yfrac > _THRESHOLD:
            Yfrac = det_pow(Yfrac, 1.0 / 3.0)
        else:
            Yfrac = (_SLOPE * Yfrac + 16.0) / 116.0
        if Zfrac > _THRESHOLD:
            Zfrac = det_pow(Zfrac, 1.0 / 3.0)
        else:
            Zfrac = (_SLOPE * Zfrac + 16.0) / 116.0

        return [
            116.0 * Yfrac - 16.0,
            500.0 * (Xfrac - Yfrac),
            200.0 * (Yfrac - Zfrac),
        ]

    @staticmethod
    @deprecated("NumPy")
    def scaleToByte(lab: Image) -> Image:
        """L*a*b* as bytes: L times 2.55, and a and b plus 128.

        Deprecated: use NumPy.

        NumPy: ``np.floor(lab.getDoubleArray().reshape(-1, 3) * [2.55, 1, 1] + [0, 128, 128] + 0.5).astype(int) % 256``
        """
        bimg = ByteImage(lab, False)

        xdim, ydim, cdim = lab.getXDim(), lab.getYDim(), lab.getCDim()
        doubles = lab.getDoubleArray().reshape(ydim, xdim, cdim)

        out = np.empty((ydim, xdim, cdim), dtype=np.int64)
        out[:, :, 0] = trunc_int32_arr(round_half_up_arr(doubles[:, :, 0] * 2.55))
        out[:, :, 1] = trunc_int32_arr(round_half_up_arr(doubles[:, :, 1] + 128.0))
        out[:, :, 2] = trunc_int32_arr(round_half_up_arr(doubles[:, :, 2] + 128.0))

        bimg.setByteArray(out.reshape(-1))
        return bimg

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return XYZ2LAB().preprocess(image)
