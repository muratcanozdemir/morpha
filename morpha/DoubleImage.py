"""The canonical floating-point image: storage is float64 in [0, 1] by
convention, though nothing enforces the range and several algorithms rely on
being able to exceed it.
"""

from __future__ import annotations

import numpy as np

from ._numerics import (
    round_half_up,
    round_half_up_arr,
    double_to_level,
    double_to_level_arr,
    level_to_double,
    wrap_int32,
    wrap_int32_arr,
)
from .Image import Image


class DoubleImage(Image):
    __slots__ = ()

    _DTYPE = np.float64

    byteToDouble = 1.0 / 255.0
    # Deprecated: nothing here reads these constants; use your own.
    MAX_VALUE = 1.0
    MIN_VALUE = 0.0

    def __init__(self, *args):
        """DoubleImage(xdim, ydim) | (xdim, ydim, cdim) | (Image, deepCopy)
        | (pixels2d), where pixels2d is indexed ``[y][x]``."""
        super().__init__()
        if len(args) == 1:
            pixels = np.asarray(args[0], dtype=np.float64)
            if pixels.ndim != 2:
                raise TypeError("DoubleImage(pixels) requires a 2-D array")
            self._initDims(pixels.shape[1], pixels.shape[0], 1)
            self._pixels[:] = pixels.ravel(order="C")
        elif len(args) == 2 and isinstance(args[0], Image):
            img, deepCopy = args
            self._initDims(img.getXDim(), img.getYDim(), img.getCDim())
            if deepCopy:
                self.setDoubleArray(img.getDoubleArray())
        elif len(args) == 2:
            self._initDims(args[0], args[1], 1)
        elif len(args) == 3:
            self._initDims(args[0], args[1], args[2])
        else:
            raise TypeError(f"DoubleImage takes 1 to 3 arguments, got {len(args)}")

    # ------------------------------------------------------------------
    def newInstanceCopy(self, deepCopy: bool) -> Image:
        return DoubleImage(self, deepCopy)

    def newInstanceDims(self, xdim: int, ydim: int, cdim: int) -> Image:
        return DoubleImage(xdim, ydim, cdim)

    def _values(self) -> np.ndarray:
        return self._pixels.copy()

    # ------------------------------------------------------------------
    def fillDouble(self, p: float) -> None:
        self._pixels[:] = p

    def fillInt(self, p: int) -> None:
        self._pixels[:] = DoubleImage.byteToDouble * p

    def fillBoolean(self, p: bool) -> None:
        self._pixels[:] = 1.0 if p else 0.0

    # ------------------------------------------------------------------
    def getBoolean(self, i: int) -> bool:
        return bool(self._pixels[i] > 0.0)

    def setBoolean(self, i: int, p: bool) -> None:
        self._pixels[i] = 1.0 if p else 0.0

    def getInt(self, i: int) -> int:
        return double_to_level(float(self._pixels[i]))

    def setInt(self, i: int, p: int) -> None:
        self._pixels[i] = level_to_double(p)

    def getByte(self, i: int) -> int:
        return wrap_int32(round_half_up(255.0 * float(self._pixels[i])))

    def setByte(self, i: int, p: int) -> None:
        self._pixels[i] = DoubleImage.byteToDouble * p

    def getDouble(self, i: int) -> float:
        return float(self._pixels[i])

    def setDouble(self, i: int, p: float) -> None:
        self._pixels[i] = p

    # ------------------------------------------------------------------
    def getDoubleArray(self) -> np.ndarray:
        return self._pixels.copy()

    def setDoubleArray(self, a: np.ndarray) -> None:
        self._pixels[:] = np.asarray(a, np.float64)

    def getByteArray(self) -> np.ndarray:
        return wrap_int32_arr(round_half_up_arr(255.0 * self._pixels)).astype(np.int64)

    def setByteArray(self, a: np.ndarray) -> None:
        self._pixels[:] = DoubleImage.byteToDouble * np.asarray(a, np.float64)

    def getBooleanArray(self) -> np.ndarray:
        return self._pixels > 0.0

    def setBooleanArray(self, a: np.ndarray) -> None:
        self._pixels[:] = np.where(np.asarray(a, bool), 1.0, 0.0)

    def getIntArray(self) -> np.ndarray:
        return double_to_level_arr(self._pixels).astype(np.int64)
