"""CIE XYZ (D65) to sRGB."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_pow_arr, round_half_up_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..._deprecation import deprecated

_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.969266, 1.8760108, 0.041556],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def _encode(linear: np.ndarray) -> np.ndarray:
    """Apply the sRGB transfer function and quantise to bytes."""
    v = np.clip(linear, 0.0, 1.0)
    srgb = np.where(v <= 0.0031308, 12.92 * v, 1.055 * det_pow_arr(v, 1.0 / 2.4) - 0.055)
    return round_half_up_arr(srgb * 255.0)


class XYZ2RGB(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = ByteImage(self.input, False)
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        if cdim != 3:
            raise GlobalException("The input must be a tristumulus XYZ image")
        xyz = self.input.getDoubleArray().reshape(ydim, xdim, cdim)
        m = _XYZ_TO_RGB
        linear = xyz[..., :1] * m[:, 0] + xyz[..., 1:2] * m[:, 1] + xyz[..., 2:] * m[:, 2]
        self.output.setByteArray(_encode(linear).reshape(-1))

    @staticmethod
    @deprecated("invoke on a 1 x 1 image")
    def convert(X: float, Y: float, Z: float) -> list[int]:
        """One XYZ pixel in RGB.

        Deprecated: use ``invoke`` on a 1 x 1 image.
        """
        m = _XYZ_TO_RGB
        return _encode(m[:, 0] * X + m[:, 1] * Y + m[:, 2] * Z).tolist()

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return XYZ2RGB().preprocess(image)
