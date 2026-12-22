"""The basis of 21 invariants of generalised colour moments, built to tolerate changes of viewpoint and
illumination.

References:

- Mindru, Tuytelaars, Van Gool and Moons (2004), https://doi.org/10.1016/j.cviu.2003.10.011
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireForeground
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


class ColorMomentInvariants(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: list[float] = UNSET
        self.xdim = 0
        self.ydim = 0
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if cdim != 3:
            raise GlobalException("Only color images are supported")

        tmp = DoubleImage(self.input, True)

        m00000 = self._moment(0, 0, tmp, 0, 0, 0)

        m00100 = self._moment(0, 0, tmp, 1, 0, 0)
        m00010 = self._moment(0, 0, tmp, 0, 1, 0)
        m00001 = self._moment(0, 0, tmp, 0, 0, 1)
        m00200 = self._moment(0, 0, tmp, 2, 0, 0)
        m00020 = self._moment(0, 0, tmp, 0, 2, 0)
        m00002 = self._moment(0, 0, tmp, 0, 0, 2)
        m00110 = self._moment(0, 0, tmp, 1, 1, 0)
        m00101 = self._moment(0, 0, tmp, 1, 0, 1)
        m00011 = self._moment(0, 0, tmp, 0, 1, 1)

        m01100 = self._moment(0, 1, tmp, 1, 0, 0)
        m01010 = self._moment(0, 1, tmp, 0, 1, 0)
        m01001 = self._moment(0, 1, tmp, 0, 0, 1)
        m01200 = self._moment(0, 1, tmp, 2, 0, 0)
        m01020 = self._moment(0, 1, tmp, 0, 2, 0)
        m01002 = self._moment(0, 1, tmp, 0, 0, 2)
        m01110 = self._moment(0, 1, tmp, 1, 1, 0)
        m01101 = self._moment(0, 1, tmp, 1, 0, 1)
        m01011 = self._moment(0, 1, tmp, 0, 1, 1)

        m10100 = self._moment(1, 0, tmp, 1, 0, 0)
        m10010 = self._moment(1, 0, tmp, 0, 1, 0)
        m10001 = self._moment(1, 0, tmp, 0, 0, 1)
        m10200 = self._moment(1, 0, tmp, 2, 0, 0)
        m10020 = self._moment(1, 0, tmp, 0, 2, 0)
        m10002 = self._moment(1, 0, tmp, 0, 0, 2)
        m10110 = self._moment(1, 0, tmp, 1, 1, 0)
        m10101 = self._moment(1, 0, tmp, 1, 0, 1)
        m10011 = self._moment(1, 0, tmp, 0, 1, 1)

        m01000 = self._moment(0, 1, tmp, 0, 0, 0)
        m10000 = self._moment(1, 0, tmp, 0, 0, 0)

        self.output = [0.0] * 21

        self.output[0] = fdiv(m00200 * m00000, m00100 * m00100)
        self.output[1] = fdiv(m00020 * m00000, m00010 * m00010)
        self.output[2] = fdiv(m00002 * m00000, m00001 * m00001)
        self.output[3] = fdiv(m00110 * m00000, m00100 * m00010)
        self.output[4] = fdiv(m00101 * m00000, m00100 * m00001)
        self.output[5] = fdiv(m00011 * m00000, m00010 * m00001)

        self.output[6] = fdiv(
            m10100 * m01010 * m00000 + m10010 * m01000 * m00100 + m10000 * m01100 * m00010,
            m00100 * m00010 * m00000,
        ) - fdiv(
            m10100 * m01000 * m00010 + m10010 * m01100 * m00000 + m10000 * m01010 * m00100,
            m00100 * m00010 * m00000,
        )

        self.output[7] = fdiv(
            m10100 * m01001 * m00000 + m10001 * m01000 * m00100 + m10000 * m01100 * m00001,
            m00100 * m00001 * m00000,
        ) - fdiv(
            m10100 * m01000 * m00001 + m10001 * m01100 * m00000 + m10000 * m01001 * m00100,
            m00100 * m00001 * m00000,
        )

        self.output[8] = fdiv(
            m10010 * m01001 * m00000 + m10001 * m01000 * m00010 + m10000 * m01010 * m00001,
            m00010 * m00001 * m00000,
        ) - fdiv(
            m10010 * m01000 * m00001 + m10001 * m01010 * m00000 + m10000 * m01001 * m00010,
            m00010 * m00001 * m00000,
        )

        self.output[9] = fdiv(
            m10200 * m01000 * m00100 + m10100 * m01200 * m00000 + m10000 * m01100 * m00200,
            m00200 * m00100 * m00000,
        ) - fdiv(
            m10200 * m01100 * m00000 + m10100 * m01000 * m00200 + m10000 * m01200 * m00100,
            m00200 * m00100 * m00000,
        )

        self.output[10] = fdiv(
            m10020 * m01000 * m00010 + m10010 * m01020 * m00000 + m10000 * m01010 * m00020,
            m00020 * m00010 * m00000,
        ) - fdiv(
            m10020 * m01010 * m00000 + m10010 * m01000 * m00020 + m10000 * m01020 * m00010,
            m00020 * m00010 * m00000,
        )

        self.output[11] = fdiv(
            m10002 * m01000 * m00001 + m10001 * m01002 * m00000 + m10000 * m01001 * m00002,
            m00002 * m00001 * m00000,
        ) - fdiv(
            m10002 * m01001 * m00000 + m10001 * m01000 * m00002 + m10000 * m01002 * m00001,
            m00002 * m00001 * m00000,
        )

        self.output[12] = fdiv(
            m10110 * m01000 * m00100 + m10100 * m01110 * m00000 + m10000 * m01100 * m00110,
            m00110 * m00100 * m00000,
        ) - fdiv(
            m10110 * m01100 * m00000 + m10100 * m01000 * m00110 + m10000 * m01110 * m00100,
            m00110 * m00100 * m00000,
        )

        self.output[13] = fdiv(
            m10101 * m01000 * m00100 + m10100 * m01101 * m00000 + m10000 * m01100 * m00101,
            m00101 * m00100 * m00000,
        ) - fdiv(
            m10101 * m01100 * m00000 + m10100 * m01000 * m00101 + m10000 * m01101 * m00100,
            m00101 * m00100 * m00000,
        )

        self.output[14] = fdiv(
            m10011 * m01000 * m00010 + m10010 * m01011 * m00000 + m10000 * m01010 * m00011,
            m00011 * m00010 * m00000,
        ) - fdiv(
            m10011 * m01010 * m00000 + m10010 * m01000 * m00011 + m10000 * m01011 * m00010,
            m00011 * m00010 * m00000,
        )

        self.output[15] = fdiv(
            m10110 * m01000 * m00010 + m10010 * m01110 * m00000 + m10000 * m01010 * m00110,
            m00110 * m00010 * m00000,
        ) - fdiv(
            m10110 * m01010 * m00000 + m10010 * m01000 * m00110 + m10000 * m01110 * m00010,
            m00110 * m00010 * m00000,
        )

        self.output[16] = fdiv(
            m10101 * m01000 * m00001 + m10001 * m01101 * m00000 + m10000 * m01001 * m00101,
            m00101 * m00001 * m00000,
        ) - fdiv(
            m10101 * m01001 * m00000 + m10001 * m01000 * m00101 + m10000 * m01101 * m00001,
            m00101 * m00001 * m00000,
        )

        self.output[17] = fdiv(
            m10011 * m01000 * m00001 + m10001 * m01011 * m00000 + m10000 * m01001 * m00011,
            m00011 * m00001 * m00000,
        ) - fdiv(
            m10011 * m01001 * m00000 + m10001 * m01000 * m00011 + m10000 * m01011 * m00001,
            m00011 * m00001 * m00000,
        )

        self.output[18] = fdiv(
            m10020 * m01000 * m00100 + m10100 * m01020 * m00000 + m10000 * m01100 * m00020,
            m00020 * m00100 * m00000,
        ) - fdiv(
            m10020 * m01100 * m00000 + m10100 * m01000 * m00020 + m10000 * m01020 * m00100,
            m00020 * m00100 * m00000,
        )

        self.output[19] = fdiv(
            m10002 * m01000 * m00010 + m10010 * m01002 * m00000 + m10000 * m01010 * m00002,
            m00002 * m00010 * m00000,
        ) - fdiv(
            m10002 * m01010 * m00000 + m10010 * m01000 * m00002 + m10000 * m01002 * m00010,
            m00002 * m00010 * m00000,
        )

        # D12^4 of red and blue.
        self.output[20] = fdiv(
            m10200 * m01001 * m00000 + m10001 * m01000 * m00200 + m10000 * m01200 * m00001,
            m00200 * m00001 * m00000,
        ) - fdiv(
            m10200 * m01000 * m00001 + m10001 * m01200 * m00000 + m10000 * m01001 * m00200,
            m00200 * m00001 * m00000,
        )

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
        requireForeground(image)
        return ColorMomentInvariants().preprocess(image)
