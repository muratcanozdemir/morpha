"""Exact signed Euclidean distance to the boundary of a binary image."""

from __future__ import annotations

import numpy as np

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....DoubleImage import DoubleImage
from ....GlobalException import GlobalException
from ....Image import Image
from .EuclideanDistanceTransform import EuclideanDistanceTransform, _squaredDistanceToSources


class SignedEuclideanDistanceTransform(Algorithm):
    """Each channel is thresholded as a boolean image. A true pixel gets the distance, in
    pixels, to the nearest false one, as ``EuclideanDistanceTransform`` does (outside the
    image counts as false). A false pixel gets minus the distance to the nearest true one.
    The zero level set therefore lies between the two classes. The result is a
    ``DoubleImage``. A channel with no true pixel raises, as there is nothing to measure
    from.
    """

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        mask = self.input.getBooleanArray().reshape(ydim, xdim, cdim)
        out = np.zeros((ydim, xdim, cdim), dtype=np.float64)
        for c in range(cdim):
            channel = mask[:, :, c]
            if not channel.any():
                raise GlobalException("The image has no foreground")
            inside = np.sqrt(EuclideanDistanceTransform._squaredDistance(channel))
            outside = np.sqrt(_squaredDistanceToSources(channel))
            out[:, :, c] = np.where(channel, inside, -outside)
        self.output = DoubleImage(self.input, False)
        self.output.setDoubleArray(out.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return SignedEuclideanDistanceTransform().preprocess(image)
