"""Mean over a square window centred on each pixel, mirrored at the border."""

from __future__ import annotations

import warnings

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...ByteImage import ByteImage
from ...DoubleImage import DoubleImage
from ...Image import Image
from .Convolution import _pad


def _running_sums(levels: np.ndarray, size: int) -> np.ndarray:
    """Window sums of integers, mirrored at the border, as differences of
    cumulative sums: exact, and as fast for a large window as for a small one."""
    r = size // 2
    for axis in (0, 1):
        widths = [(0, 0), (0, 0)]
        widths[axis] = (r + 1, r)
        total = _pad(levels, widths[0], widths[1]).cumsum(axis=axis)
        n = total.shape[axis]
        levels = total.take(range(size, n), axis) - total.take(range(n - size), axis)
    return levels


def _direct_sums(values: np.ndarray, size: int) -> np.ndarray:
    """Window sums of doubles, one axis at a time. Running sums would carry
    rounding errors, infinities and NaNs from one window into the next."""
    r = size // 2
    for axis in (0, 1):
        widths = [(0, 0), (0, 0)]
        widths[axis] = (r, r)
        padded = np.moveaxis(_pad(values, widths[0], widths[1]), axis, 0)
        total = np.zeros_like(np.moveaxis(values, axis, 0))
        for k in range(size):
            total += padded[k : k + len(total)]
        values = np.moveaxis(total, 0, axis)
    return values


class MeanFilter(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.inputImage: Image = UNSET
        self.size: int = UNSET
        self.inputFields = "inputImage,size"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.size < 3:
            self.size = 3
            warnings.warn("kernel size too small, increased to 3", stacklevel=2)
        if self.size % 2 == 0:
            self.size += 1
            warnings.warn(f"kernel size modified to odd size {self.size}", stacklevel=2)

        image = self.inputImage
        shape = (image.getYDim(), image.getXDim(), image.getCDim())
        area = self.size * self.size
        if isinstance(image, ByteImage):
            sums = _running_sums(image.getByteArray().reshape(shape), self.size)
            means = sums / (255 * area)
        elif isinstance(image, BooleanImage):
            levels = image.getBooleanArray().astype(np.int64).reshape(shape)
            means = _running_sums(levels, self.size) / area
        else:
            means = _direct_sums(image.getDoubleArray().reshape(shape), self.size) / area
        self.output = DoubleImage(image, False)
        self.output.setDoubleArray(means.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, size: int) -> AnyImage:
        return MeanFilter().preprocess(image, size)
