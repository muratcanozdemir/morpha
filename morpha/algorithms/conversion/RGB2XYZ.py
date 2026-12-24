"""sRGB to CIE XYZ (D65)."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_pow_arr
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    """Undo the sRGB transfer function (IEC 61966-2-1) on values in [0, 1]."""
    return np.where(v <= 0.04045, v / 12.92, det_pow_arr((v + 0.055) / 1.055, 2.4))


class RGB2XYZ(Algorithm):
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
            raise GlobalException("The input must be a tristumulus RGB image")

        requireByteRange(self.input)
        rgb = self.input.getByteArray().reshape(ydim, xdim, cdim).astype(np.float64)
        N = srgb_to_linear(rgb / 255.0)
        rN, gN, bN = N[:, :, 0], N[:, :, 1], N[:, :, 2]

        xyz = np.empty((ydim, xdim, cdim), dtype=np.float64)
        xyz[:, :, 0] = 0.4124564 * rN + 0.3575761 * gN + 0.1804375 * bN
        xyz[:, :, 1] = 0.2126729 * rN + 0.7151522 * gN + 0.072175 * bN
        xyz[:, :, 2] = 0.0193339 * rN + 0.119192 * gN + 0.9503041 * bN

        self.output.setDoubleArray(xyz.reshape(-1))

    @staticmethod
    def convert(r: float, g: float, b: float) -> list[float]:
        rN, gN, bN = srgb_to_linear(np.array([r, g, b]) / 255.0).tolist()

        return [
            0.4124564 * rN + 0.3575761 * gN + 0.1804375 * bN,
            0.2126729 * rN + 0.7151522 * gN + 0.072175 * bN,
            0.0193339 * rN + 0.119192 * gN + 0.9503041 * bN,
        ]

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return RGB2XYZ().preprocess(image)
