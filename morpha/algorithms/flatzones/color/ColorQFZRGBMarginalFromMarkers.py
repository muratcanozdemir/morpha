"""As ``ColorQFZRGBMarginal``, keeping only the components that contain a marker pixel; the
rest is labelled 0.
"""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ...._validate import requireByteRange
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage
from .._constrained import marginal_zones, relabel


class ColorQFZRGBMarginalFromMarkers(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image = UNSET
        self.alpha: int = UNSET
        self.omega: int = UNSET
        self.mask: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,alpha,omega,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")
        if not (0 <= self.alpha <= 255 and 0 <= self.omega <= 255):
            raise GlobalException("Arguments out of range.")
        requireByteRange(self.input)
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        values = self.input.getByteArray().reshape(ydim, xdim, self.input.getCDim()).astype("int64")
        labels, _ = marginal_zones(values, self.alpha, self.omega, self.connectivity)
        if self.mask.getXDim() != xdim or self.mask.getYDim() != ydim:
            raise GlobalException("The mask and the image must be of the same size")
        marks = self.mask.getBooleanArray().reshape(ydim, xdim, self.mask.getCDim())
        marked = marks.any(axis=2)
        labels = relabel(np.where(np.isin(labels, labels[marked]), labels, 0))
        self.output = IntegerImage(xdim, ydim, 1)
        self.output.setIntArray(labels.ravel())

    @staticmethod
    def invoke(
        img: AnyImage, alpha: int, omega: int, mask: AnyImage, connectivity: int = 8
    ) -> AnyImage:
        algorithm = ColorQFZRGBMarginalFromMarkers()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega, mask)
