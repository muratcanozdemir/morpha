"""Gaussian smoothing, mirrored at the border."""

from __future__ import annotations

import numpy as np

from ..._numerics import det_exp_arr
from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from .Convolution import _pad

# The kernel reaches 4 standard deviations each way, so this bounds its cost.
_MAX_SIGMA = 1000.0


def _weights(sigma: float) -> np.ndarray:
    """A sampled Gaussian cut at 4 standard deviations and summing to 1."""
    radius = int(4.0 * sigma + 0.5)
    if radius == 0:
        return np.ones(1)
    offsets = np.arange(-radius, radius + 1) / sigma
    weights = det_exp_arr(-0.5 * offsets * offsets)
    return weights / weights.sum()


def _blur(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``(height, width, channels)`` convolved with ``weights`` along both axes."""
    r = len(weights) // 2
    for axis in (0, 1):
        widths = [(0, 0), (0, 0)]
        widths[axis] = (r, r)
        padded = np.moveaxis(_pad(values, widths[0], widths[1]), axis, 0)
        total = np.zeros_like(np.moveaxis(values, axis, 0))
        for k, weight in enumerate(weights):
            total += weight * padded[k : k + len(total)]
        values = np.moveaxis(total, 0, axis)
    return values


class GaussianFilter(Algorithm):
    """Each channel convolved with a Gaussian of standard deviation ``sigma``
    pixels, as ``scipy.ndimage.gaussian_filter`` with ``mode="mirror"``. The
    result is a ``DoubleImage``. ``sigma`` runs from 0, which smooths nothing,
    to 1000.

    ``noise.Gaussian`` is something else: it adds noise."""

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.sigma: float = UNSET
        self.inputFields = "input,sigma"
        self.outputFields = "output"

    def execute(self) -> None:
        if not 0.0 <= self.sigma <= _MAX_SIGMA:
            raise GlobalException(f"sigma must be from 0 to {_MAX_SIGMA:g}, got {self.sigma}")
        image = self.input
        shape = (image.getYDim(), image.getXDim(), image.getCDim())
        values = image.getDoubleArray().reshape(shape)
        self.output = DoubleImage(image, False)
        self.output.setDoubleArray(_blur(values, _weights(float(self.sigma))).reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, sigma: float) -> AnyImage:
        return GaussianFilter().preprocess(image, sigma)
