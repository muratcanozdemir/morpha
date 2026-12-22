"""Per-channel histogram with a chosen number of bins."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireAtLeast, requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class CustomHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.inputImage: Image = UNSET
        self.normalized: bool = UNSET
        self.bins: int = UNSET
        self.inputFields = "inputImage, normalized, bins"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.inputImage)
        xdim = self.inputImage.getXDim()
        ydim = self.inputImage.getYDim()
        cdim = self.inputImage.getCDim()
        bins = self.bins

        requireAtLeast("bins", bins, 1)
        pixels = self.inputImage.getByteArray().reshape(ydim, xdim, cdim)
        counts = np.empty((cdim, bins), dtype=np.float64)
        for c in range(cdim):
            chan = pixels[:, :, c].T.ravel()  # x-major, y-minor scan order
            bad = chan >= bins
            if bad.any():
                bad_value = int(chan[bad][0])
                raise GlobalException(f"A pixel value is beyond the allowed bin size! {bad_value}")
            counts[c] = np.bincount(chan, minlength=bins)

        if self.normalized:
            counts /= xdim * ydim

        self.output = counts.reshape(-1).tolist()

    @staticmethod
    def invoke(image: Image | np.ndarray, normalized: bool, bins: int) -> list[float]:
        return CustomHistogram().preprocess(image, normalized, bins)
