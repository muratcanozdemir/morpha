"""CIE XYZ to CIE L*a*b* (D65 white)."""

from __future__ import annotations

import numpy as np

from ..._numerics import det_pow, det_pow_arr, round_half_up_arr, trunc_int32_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image

_THRESHOLD = 0.008855999999999999


class XYZ2LAB(Algorithm):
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
            raise GlobalException("The input must be a color image")

        # Elementwise per-channel formula, each branch selected only by that pixel's own value
        # -- vectorizes losslessly. The cube-root branch (a non-integer exponent) is only
        # valid for Xfrac/Yfrac/Zfrac > 0, which the `> _THRESHOLD` guard ensures for the
        # *selected* result, but np.where still evaluates both branches eagerly, so the power
        # is computed under an errstate guard to silence the (discarded) invalid-value warning
        # from the not-taken branch's <=0 inputs.
        xyz = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        x_, y_, z_ = xyz[:, :, 0], xyz[:, :, 1], xyz[:, :, 2]

        Xn, Yn, Zn = 0.95047, 1.0, 1.08883
        Xfrac, Yfrac, Zfrac = x_ / Xn, y_ / Yn, z_ / Zn

        with np.errstate(invalid="ignore"):
            Xfrac = np.where(
                Xfrac > _THRESHOLD,
                det_pow_arr(Xfrac, 1.0 / 3.0),
                (903.29999999999995 * Xfrac + 16.0) / 116.0,
            )
            Yfrac = np.where(
                Yfrac > _THRESHOLD,
                det_pow_arr(Yfrac, 1.0 / 3.0),
                (903.29999999999995 * Yfrac + 16.0) / 116.0,
            )
            Zfrac = np.where(
                Zfrac > _THRESHOLD,
                det_pow_arr(Zfrac, 1.0 / 3.0),
                (903.29999999999995 * Zfrac + 16.0) / 116.0,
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
            Xfrac = (903.29999999999995 * Xfrac + 16.0) / 116.0
        if Yfrac > _THRESHOLD:
            Yfrac = det_pow(Yfrac, 1.0 / 3.0)
        else:
            Yfrac = (903.29999999999995 * Yfrac + 16.0) / 116.0
        if Zfrac > _THRESHOLD:
            Zfrac = det_pow(Zfrac, 1.0 / 3.0)
        else:
            Zfrac = (903.29999999999995 * Zfrac + 16.0) / 116.0

        return [
            116.0 * Yfrac - 16.0,
            500.0 * (Xfrac - Yfrac),
            200.0 * (Yfrac - Zfrac),
        ]

    @staticmethod
    def scaleToByte(lab: Image) -> Image:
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
    def invoke(image: Image) -> Image:
        return XYZ2LAB().preprocess(image)
