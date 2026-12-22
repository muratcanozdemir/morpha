"""Multi-scale saliency: the L*a*b* distance of each pixel from its surroundings (Achanta et al.),
averaged over quasi-flat zones.
``alpha`` is the tolerance of the zones, in grey levels.

References:

- Achanta, Estrada, Wils and Susstrunk (2008), https://doi.org/10.1007/978-3-540-79547-6_7
"""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._validate import requireLabels
from ..._typing import UNSET
from ..._numerics import round_half_up_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..conversion.RGB2XYZ import RGB2XYZ
from ..conversion.XYZ2LAB import XYZ2LAB
from ..flatzones.color.ColorQFZRGBMarginal import ColorQFZRGBMarginal


class SaliencyMap(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.alpha: int = UNSET
        self.inputFields = "input, alpha"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        lab = XYZ2LAB.invoke(RGB2XYZ.invoke(self.input))
        pixels = lab.getDoubleArray().reshape(ydim, xdim, 3)
        integral = np.zeros((ydim + 1, xdim + 1, 3))
        integral[1:, 1:] = pixels.cumsum(axis=0).cumsum(axis=1)
        X, Y = np.meshgrid(np.arange(xdim), np.arange(ydim))
        sizes = [min(xdim, ydim) // d for d in (8, 4, 2)]
        total = np.zeros((ydim, xdim))
        for size in sizes:
            r = size // 2
            x0, x1 = np.maximum(X - r, 0), np.minimum(X + r + 1, xdim)
            y0, y1 = np.maximum(Y - r, 0), np.minimum(Y + r + 1, ydim)
            mean = (integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]) / (
                (x1 - x0) * (y1 - y0)
            )[:, :, None]
            total += np.sqrt(np.square(mean - pixels).sum(axis=2))
        saliency = np.minimum(round_half_up_arr(total / len(sizes)), 255).reshape(-1)
        # Average the saliency over each quasi-flat zone of the input.
        regions = (
            requireLabels(ColorQFZRGBMarginal.invoke(self.input, self.alpha, self.alpha))
            .getIntArray()
            .reshape(-1)
        )
        _, regions = np.unique(regions, return_inverse=True)
        regions = regions.reshape(-1)
        means = np.bincount(regions, weights=saliency) / np.bincount(regions)
        self.output = ByteImage(xdim, ydim, 1)
        self.output.setByteArray(means[regions].astype(np.int64))

    @staticmethod
    def invoke(img: AnyImage, alpha: int = 50) -> AnyImage:
        return SaliencyMap().preprocess(img, alpha)
