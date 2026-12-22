"""27 generalised colour moments ``sum(x^p y^q R^a G^b B^c)``, normalised by the pixel count.

References:

- Mindru, Tuytelaars, Van Gool and Moons (2004), https://doi.org/10.1016/j.cviu.2003.10.011
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


def _powArr(a: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.ones_like(a)
    if n == 1:
        return a
    if n == 2:
        return a * a
    raise ValueError(f"_powArr only supports exponents 0, 1, 2; got {n}")


class ColorMoments(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: list[float] = UNSET
        self.inputFields = "input"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        cdim = self.input.getCDim()
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")

        tmp = DoubleImage(self.input, True)

        self.output = [0.0] * 27

        avg = self._moment(0, 0, tmp, 0, 0, 0)

        self.output[0] = fdiv(self._moment(0, 0, tmp, 1, 0, 0), avg)
        self.output[1] = fdiv(self._moment(0, 0, tmp, 0, 1, 0), avg)
        self.output[2] = fdiv(self._moment(0, 0, tmp, 0, 0, 1), avg)
        self.output[3] = fdiv(self._moment(0, 0, tmp, 2, 0, 0), avg)
        self.output[4] = fdiv(self._moment(0, 0, tmp, 0, 2, 0), avg)
        self.output[5] = fdiv(self._moment(0, 0, tmp, 0, 0, 2), avg)
        self.output[6] = fdiv(self._moment(0, 0, tmp, 1, 1, 0), avg)
        self.output[7] = fdiv(self._moment(0, 0, tmp, 1, 0, 1), avg)
        self.output[8] = fdiv(self._moment(0, 0, tmp, 0, 1, 1), avg)

        self.output[9] = fdiv(self._moment(0, 1, tmp, 1, 0, 0), avg)
        self.output[10] = fdiv(self._moment(0, 1, tmp, 0, 1, 0), avg)
        self.output[11] = fdiv(self._moment(0, 1, tmp, 0, 0, 1), avg)
        self.output[12] = fdiv(self._moment(0, 1, tmp, 2, 0, 0), avg)
        self.output[13] = fdiv(self._moment(0, 1, tmp, 0, 2, 0), avg)
        self.output[14] = fdiv(self._moment(0, 1, tmp, 0, 0, 2), avg)
        self.output[15] = fdiv(self._moment(0, 1, tmp, 1, 1, 0), avg)
        self.output[16] = fdiv(self._moment(0, 1, tmp, 1, 0, 1), avg)
        self.output[17] = fdiv(self._moment(0, 1, tmp, 0, 1, 1), avg)

        self.output[18] = fdiv(self._moment(1, 0, tmp, 1, 0, 0), avg)
        self.output[19] = fdiv(self._moment(1, 0, tmp, 0, 1, 0), avg)
        self.output[20] = fdiv(self._moment(1, 0, tmp, 0, 0, 1), avg)
        self.output[21] = fdiv(self._moment(1, 0, tmp, 2, 0, 0), avg)
        self.output[22] = fdiv(self._moment(1, 0, tmp, 0, 2, 0), avg)
        self.output[23] = fdiv(self._moment(1, 0, tmp, 0, 0, 2), avg)
        self.output[24] = fdiv(self._moment(1, 0, tmp, 1, 1, 0), avg)
        self.output[25] = fdiv(self._moment(1, 0, tmp, 1, 0, 1), avg)
        self.output[26] = fdiv(self._moment(1, 0, tmp, 0, 1, 1), avg)

    def _moment(self, p: int, q: int, tmp: Image, r: int, g: int, b: int) -> float:
        arr = tmp.getDoubleArray().reshape(self.ydim, self.xdim, 3).transpose(1, 0, 2)
        red, green, blue = arr[..., 0], arr[..., 1], arr[..., 2]

        x = np.arange(self.xdim, dtype=np.float64).reshape(-1, 1)
        y = np.arange(self.ydim, dtype=np.float64).reshape(1, -1)

        with np.errstate(over="ignore", invalid="ignore"):
            term = (
                _powArr(x + 1, p)
                * _powArr(y + 1, q)
                * _powArr(red, r)
                * _powArr(green, g)
                * _powArr(blue, b)
            )

            flat = term.reshape(-1)
            return float(np.cumsum(flat)[-1]) if flat.size else 0.0

    @staticmethod
    def invoke(image: Image | np.ndarray) -> list[float]:
        return ColorMoments().preprocess(image)
