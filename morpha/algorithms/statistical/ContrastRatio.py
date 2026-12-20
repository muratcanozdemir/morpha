"""``max - min`` of a mono-channel image, optionally under a mask."""

from __future__ import annotations

import numpy as np

from ..._validate import requireSameDimensions
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class ContrastRatio(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float | None = None
        self.input: Image | None = None
        self.mask: Image | None = None
        self.inputFields = "input, mask"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only monochannel images for now...")
        if self.mask is not None:
            requireSameDimensions(self.input, self.mask)
        values = self.input.getDoubleArray()
        if self.mask is not None:
            values = values[self.mask.getBooleanArray()]
        values = values[~np.isnan(values)]
        self.output = float(values.max() - values.min()) if values.size else 0.0

    @staticmethod
    def invoke(img: Image, mask: Image | None = None) -> float:
        return ContrastRatio().preprocess(img, mask)
