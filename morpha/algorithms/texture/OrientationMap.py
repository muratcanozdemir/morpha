"""Dominant local orientation in [0, 1], from the squared-gradient average over a window."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import requireFinite
from ..._numerics import det_atan2_arr, det_cos_arr, det_sin_arr
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se.FlatSE import FlatSE


class OrientationMap(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.maskSize: int = UNSET
        self._xdim: int = 0
        self._ydim: int = 0
        self.inputFields = "input, maskSize"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("The input image must be grayscale")
        if self.maskSize < 3:
            raise GlobalException("Invalid mask size")
        requireFinite(self.input)

        self._xdim = self.input.getXDim()
        self._ydim = self.input.getYDim()

        theta_arr, mod_arr = self._computeGradient()

        theta = DoubleImage(self.input, False)
        theta.setDoubleArray(theta_arr.reshape(-1))

        mod = DoubleImage(self.input, False)
        mod.setDoubleArray(mod_arr.reshape(-1))

        self.output = DoubleImage(self.input, False)
        self.output.fill(0.0)

        se = FlatSE.square(self.maskSize)
        dist = self._computeDominantOrientation(theta_arr, mod_arr, se.getCoords())
        outArr = np.zeros((self._ydim, self._xdim), dtype=np.float64)
        outArr[1:-1, 1:-1] = dist[1:-1, 1:-1]
        self.output.setDoubleArray(outArr.reshape(-1))

    def _computeGradient(self) -> tuple[np.ndarray, np.ndarray]:
        """Centred-difference gradient of the interior pixels, as orientation and magnitude."""
        inputArr = self.input.getDoubleArray().reshape(self._ydim, self._xdim)

        # Orientations don't depend on the scale, and squares of huge differences overflow.
        peak = float(np.abs(inputArr).max())
        if peak > 1e100:
            inputArr = inputArr / peak

        theta_arr = np.zeros((self._ydim, self._xdim), dtype=np.float64)
        mod_arr = np.zeros((self._ydim, self._xdim), dtype=np.float64)

        if self._xdim > 2 and self._ydim > 2:
            dx = inputArr[1:-1, 0:-2] - inputArr[1:-1, 2:]
            dy = inputArr[0:-2, 1:-1] - inputArr[2:, 1:-1]

            with np.errstate(over="ignore", invalid="ignore"):
                theta_arr[1:-1, 1:-1] = det_atan2_arr(dy, dx)
                m = np.sqrt(dx * dx + dy * dy)
            mod_arr[1:-1, 1:-1] = m

        return theta_arr, mod_arr

    def _computeDominantOrientation(
        self, theta_arr: np.ndarray, mod_arr: np.ndarray, coords
    ) -> np.ndarray:
        t = theta_arr + math.pi
        with np.errstate(over="ignore", invalid="ignore"):
            m2 = mod_arr * mod_arr
            contrib1 = m2 * det_sin_arr(t * 2.0)
            contrib2 = m2 * det_cos_arr(t * 2.0)

        tmp1 = np.zeros((self._ydim, self._xdim), dtype=np.float64)
        tmp2 = np.zeros((self._ydim, self._xdim), dtype=np.float64)

        for p in coords:
            px, py = p.x, p.y
            dx0, dx1 = max(0, px), min(self._xdim, px + self._xdim)
            dy0, dy1 = max(0, py), min(self._ydim, py + self._ydim)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            sx0, sx1 = dx0 - px, dx1 - px
            sy0, sy1 = dy0 - py, dy1 - py
            tmp1[dy0:dy1, dx0:dx1] += contrib1[sy0:sy1, sx0:sx1]
            tmp2[dy0:dy1, dx0:dx1] += contrib2[sy0:sy1, sx0:sx1]

        with np.errstate(over="ignore", invalid="ignore"):
            return (det_atan2_arr(tmp1, tmp2) + math.pi) / (2.0 * math.pi)

    @staticmethod
    def invoke(image: AnyImage, maskSize: int) -> AnyImage:
        return OrientationMap().preprocess(image, maskSize)
