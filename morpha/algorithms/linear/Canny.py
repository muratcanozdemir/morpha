"""Canny edge detector: Gaussian smoothing, maxima of the gradient magnitude along the gradient
direction, then hysteresis.

The thresholds apply to the Sobel gradient magnitude divided by 4, which for a sharp step of
height ``h`` peaks near ``h / 2`` after the smoothing.

References:

- Canny (1986), https://doi.org/10.1109/TPAMI.1986.4767851
"""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...Image import Image
from ...util.se import NonFlatSE
from ..segmentation.HysteresisThreshold import HysteresisThreshold
from .Convolution import Convolution
from .Sobel import Sobel

_GAUSSIAN_KERNEL = [
    [2.0, 4.0, 5.0, 4.0, 2.0],
    [4.0, 9.0, 12.0, 9.0, 4.0],
    [5.0, 12.0, 15.0, 12.0, 5.0],
    [4.0, 9.0, 12.0, 9.0, 4.0],
    [2.0, 4.0, 5.0, 4.0, 2.0],
]


def _suppress(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """The gradient magnitude where it is at least as large as on both sides along the gradient,
    and 0 elsewhere and on the border. A side between two pixels is interpolated linearly."""
    magnitude = np.sqrt(gx * gx + gy * gy)
    out = np.zeros_like(magnitude)
    height, width = magnitude.shape
    if height < 3 or width < 3:
        return out
    y, x = np.mgrid[1 : height - 1, 1 : width - 1]
    u, v, m = gx[1:-1, 1:-1], gy[1:-1, 1:-1], magnitude[1:-1, 1:-1]
    across = np.abs(u) >= np.abs(v)
    sx = np.where(u >= 0, 1, -1)
    sy = np.where(v >= 0, 1, -1)
    large = np.maximum(np.abs(u), np.abs(v))
    weight = np.divide(
        np.minimum(np.abs(u), np.abs(v)), large, out=np.zeros_like(large), where=large > 0
    )
    keep = m > 0
    for side in (1, -1):
        # The neighbour along the larger component, and the diagonal one beyond it.
        straight = magnitude[y + side * np.where(across, 0, sy), x + side * np.where(across, sx, 0)]
        diagonal = magnitude[y + side * sy, x + side * sx]
        keep &= m >= (1.0 - weight) * straight + weight * diagonal
    out[1:-1, 1:-1] = np.where(keep, m, 0.0)
    return out


class Canny(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.lowThreshold: float = UNSET
        self.highThreshold: float = UNSET
        self.inputFields = "input,lowThreshold,highThreshold"
        self.outputFields = "output"

    def execute(self) -> None:
        kernel = NonFlatSE(Point(2, 2), _GAUSSIAN_KERNEL)
        smooth = Convolution.invoke(self.input, kernel)
        shape = (self.input.getYDim(), self.input.getXDim(), self.input.getCDim())
        gx, gy = (
            Sobel.invoke(smooth, kind, False).getDoubleArray().reshape(shape) / 4.0
            for kind in (Sobel.GX, Sobel.GY)
        )
        ridges = np.stack([_suppress(gx[:, :, c], gy[:, :, c]) for c in range(shape[2])], axis=2)
        thin = DoubleImage(self.input, False)
        thin.setDoubleArray(ridges.reshape(-1))
        edges = HysteresisThreshold.invoke(thin, self.lowThreshold, self.highThreshold)
        self.output = DoubleImage(self.input, False)
        self.output.setDoubleArray(edges.getDoubleArray())

    @staticmethod
    def invoke(image: AnyImage, lowThreshold: float, highThreshold: float) -> AnyImage:
        return Canny().preprocess(image, lowThreshold, highThreshold)
