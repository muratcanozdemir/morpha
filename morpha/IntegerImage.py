"""Storage is signed 32-bit. Used mostly for label images, where the full int
range is needed and the byte/double views are incidental.
"""

from __future__ import annotations

import numpy as np

from ._numerics import (
    INT_MAX,
    INT_MIN,
    byte_to_level,
    level_to_byte,
    double_to_level,
    double_to_level_arr,
    level_to_double,
    wrap_int32,
    wrap_int32_arr,
)
from .Image import Image


class IntegerImage(Image):
    __slots__ = ()

    _DTYPE = np.int32

    # Deprecated: nothing here reads these constants; use your own.
    MAX_VALUE = INT_MAX
    MIN_VALUE = INT_MIN

    def __init__(self, *args):
        """IntegerImage(xdim, ydim) | (xdim, ydim, cdim) | (Image, deepCopy)."""
        super().__init__()
        if len(args) == 2 and isinstance(args[0], Image):
            img, deepCopy = args
            self._initDims(img.getXDim(), img.getYDim(), img.getCDim())
            if deepCopy:
                for i in range(self._pixels.size):
                    self.setInt(i, img.getInt(i))
        elif len(args) == 2:
            self._initDims(args[0], args[1], 1)
        elif len(args) == 3:
            self._initDims(args[0], args[1], args[2])
        else:
            raise TypeError(f"IntegerImage takes 2 or 3 arguments, got {len(args)}")

    def getPixels(self) -> np.ndarray:
        return self._pixels

    # ------------------------------------------------------------------
    def newInstanceCopy(self, deepCopy: bool) -> Image:
        return IntegerImage(self, deepCopy)

    def newInstanceDims(self, xdim: int, ydim: int, cdim: int) -> Image:
        return IntegerImage(xdim, ydim, cdim)

    def _values(self) -> np.ndarray:
        return self._pixels.copy()

    # ------------------------------------------------------------------
    def fillDouble(self, p: float) -> None:
        self._pixels[:] = double_to_level(p)

    def fillInt(self, p: int) -> None:
        self._pixels[:] = wrap_int32(p)

    def fillBoolean(self, p: bool) -> None:
        self._pixels[:] = INT_MAX if p else INT_MIN

    # ------------------------------------------------------------------
    def getBoolean(self, i: int) -> bool:
        return bool(self._pixels[i] > INT_MIN)

    def setBoolean(self, i: int, p: bool) -> None:
        self._pixels[i] = INT_MAX if p else INT_MIN

    def getByte(self, i: int) -> int:
        return level_to_byte(int(self._pixels[i]))

    def setByte(self, i: int, p: int) -> None:
        self._pixels[i] = byte_to_level(int(p))

    def getInt(self, i: int) -> int:
        return int(self._pixels[i])

    def setInt(self, i: int, p: int) -> None:
        self._pixels[i] = wrap_int32(p)

    def getDouble(self, i: int) -> float:
        return level_to_double(int(self._pixels[i]))

    def setDouble(self, i: int, p: float) -> None:
        self._pixels[i] = double_to_level(p)

    # ------------------------------------------------------------------
    def getDoubleArray(self) -> np.ndarray:
        return level_to_double(self._pixels.astype(np.int64))

    def setDoubleArray(self, a: np.ndarray) -> None:
        self._pixels[:] = double_to_level_arr(a)

    def getByteArray(self) -> np.ndarray:
        return level_to_byte(self._pixels.astype(np.int64))

    def setByteArray(self, a: np.ndarray) -> None:
        self._pixels[:] = byte_to_level(np.asarray(a, np.int64))

    def getBooleanArray(self) -> np.ndarray:
        return self._pixels > INT_MIN

    def setBooleanArray(self, a: np.ndarray) -> None:
        self._pixels[:] = np.where(np.asarray(a, bool), INT_MAX, INT_MIN).astype(np.int32)

    def getIntArray(self) -> np.ndarray:
        return self._pixels.astype(np.int64)

    def setIntArray(self, a: np.ndarray) -> None:
        self._pixels[:] = wrap_int32_arr(a)
