"""Magnitude of the Zernike moment (n, m) over the disc circumscribing a mono-channel image,
normalised by the total intensity.

References:

- Teague (1980), https://doi.org/10.1364/JOSA.70.000920
"""

from __future__ import annotations

import math

import numpy as np

from ..._validate import requireForeground
from ..._numerics import det_atan2_arr, det_cos_arr, det_pow_arr, det_sin_arr, fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class ZernikeMoment(Algorithm):
    def __init__(self):
        super().__init__()
        self.moment: float | None = None
        self.input: Image | None = None
        self.m: int | None = None
        self.n: int | None = None
        self.xdim = 0
        self.ydim = 0
        self.inputFields = "input, n, m"
        self.outputFields = "moment"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        if (self.n - abs(self.m)) % 2 != 0 or abs(self.m) > self.n:
            raise GlobalException("n - |m| must be even and not negative")
        self.m = abs(self.m)

        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        diff = self.n - abs(self.m)
        if self.n < 0 or abs(self.m) > self.n or diff % 2 != 0:
            raise ValueError(f"zer_mom: n = {self.n}, m = {self.m}, n - |m| = {diff}")

        # The centre of the image, between pixels where a side is even, so that mirrored and
        # rotated images have the same magnitudes.
        i_0 = (self.xdim - 1) / 2.0
        j_0 = (self.ydim - 1) / 2.0
        i_scale = math.sqrt(2.0) * i_0
        j_scale = math.sqrt(2.0) * j_0

        _y, _x = np.mgrid[0 : self.ydim, 0 : self.xdim]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (_x - i_0) / i_scale
            y = (_y - j_0) / j_scale
            r2 = x * x + y * y
            inside = r2 <= 1.0 + 1.0e-12
        x, y, r2 = x[inside], y[inside], r2[inside]
        p = self.input.getDoubleArray().reshape(self.ydim, self.xdim)[inside]

        r = np.zeros_like(r2)
        for coef, exponent in self._zer_pol_R_terms(self.n, self.m):
            r = r + coef * det_pow_arr(r2, exponent)
        arg = self.m * det_atan2_arr(y, x)
        v_real = r * det_cos_arr(arg)
        v_imag = r * det_sin_arr(arg)

        mass = _sequential_sum(p)
        real = fdiv(_sequential_sum(p * v_real) * (self.n + 1), mass)
        imag = fdiv(_sequential_sum(p * v_imag) * (self.n + 1), mass)
        self.moment = math.sqrt(real * real + imag * imag)

    @staticmethod
    def _zer_pol_R_terms(n: int, m_in: int) -> list[tuple[float, float]]:
        """``(coefficient, exponent of r**2)`` pairs of the radial polynomial."""
        m = abs(m_in)
        if (n - m) % 2 != 0:
            raise ValueError("zer_pol_R: n - |m| is odd")
        f = math.factorial
        return [
            (
                (1 - 2 * (s % 2)) * f(n - s) / (f(s) * f((n + m) // 2 - s) * f((n - m) // 2 - s)),
                n / 2.0 - s,
            )
            for s in range((n - m) // 2 + 1)
        ]

    @staticmethod
    def invoke(input: Image, n: int, m: int) -> float:
        requireForeground(input)
        return ZernikeMoment().preprocess(input, n, m)


def _sequential_sum(a: np.ndarray) -> float:
    """``total = 0.0; for v in a: total += v`` -- same rounding, in C."""
    return float(np.cumsum(np.concatenate(([0.0], a)))[-1])
