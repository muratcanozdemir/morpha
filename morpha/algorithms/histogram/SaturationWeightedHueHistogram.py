"""12-bin circular hue histogram of an HSY image. Each pixel is weighted by a sigmoid of its
saturation; nearly grey or nearly black pixels are ignored.
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._numerics import det_exp_arr
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image

_FLOOR = 0.04705882352941176
_NBINS = 12


class SaturationWeightedHueHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.hsy: Image = UNSET
        self.inputFields = "hsy"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim, ydim, cdim = self.hsy.getXDim(), self.hsy.getYDim(), self.hsy.getCDim()
        if cdim != 3:
            raise GlobalException("cdim error")
        pixels = self.hsy.getDoubleArray().reshape(ydim, xdim, cdim)
        hue = pixels[:, :, 0].ravel()
        sat = pixels[:, :, 1].ravel()
        lum = pixels[:, :, 2].ravel()
        mask = (sat >= _FLOOR) & (lum >= _FLOOR)
        # Hue is circular: 1.0 falls in the same bin as 0.0.
        idx = np.floor(hue[mask] * _NBINS).astype(np.int64) % _NBINS
        weights = self._sigma_arr(sat[mask])
        counts = np.bincount(idx, weights=weights, minlength=_NBINS)
        total = float(weights.sum())
        self.output = (counts / total if total > 0.0 else counts).tolist()

    @staticmethod
    def _sigma_arr(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + det_exp_arr(-5.0 * (z - 0.5)))

    @staticmethod
    def invoke(hsy: Image | np.ndarray) -> list[float]:
        return SaturationWeightedHueHistogram().preprocess(hsy)
