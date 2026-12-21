"""Multi-scale saliency: the L*a*b* distance of each pixel from its surroundings (Achanta et al.),
averaged over quasi-flat zones.

References:

- Achanta, Hemami, Estrada and Susstrunk (2009), https://doi.org/10.1109/CVPR.2009.5206596
"""

from __future__ import annotations

import numpy as np

from ..._numerics import round_half_up_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..conversion.RGB2XYZ import RGB2XYZ
from ..conversion.XYZ2LAB import XYZ2LAB
from ..flatzones.color.ColorQFZRGBMarginal import ColorQFZRGBMarginal


class SaliencyMap(Algorithm):
    alpha = 50  # quasi-flat zone tolerance used to smooth the map

    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        lab = XYZ2LAB.scaleToByte(XYZ2LAB.invoke(RGB2XYZ.invoke(self.input)))
        pixels = lab.getDoubleArray().reshape(ydim, xdim, 3)
        integral = np.zeros((ydim + 1, xdim + 1, 3))
        integral[1:, 1:] = pixels.cumsum(axis=0).cumsum(axis=1)
        X, Y = np.meshgrid(np.arange(xdim), np.arange(ydim))
        sizes = [min(xdim, ydim) // d for d in (8, 4, 2)]
        total = np.zeros((ydim, xdim), dtype=np.int64)
        for size in sizes:
            r = size // 2
            x0, x1 = np.maximum(X - r, 0), np.minimum(X + r + 1, xdim)
            y0, y1 = np.maximum(Y - r, 0), np.minimum(Y + r + 1, ydim)
            mean = (integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]) / (
                (x1 - x0) * (y1 - y0)
            )[:, :, None]
            distance = np.sqrt((np.square(mean - pixels)).sum(axis=2) / 3.0)
            total += round_half_up_arr(distance * 255.0)
        saliency = (total // len(sizes)).reshape(-1)
        # Average the saliency over each quasi-flat zone of the input.
        regions = (
            ColorQFZRGBMarginal.invoke(self.input, self.alpha, self.alpha).getIntArray().reshape(-1)
        )
        _, regions = np.unique(regions, return_inverse=True)
        regions = regions.reshape(-1)
        means = np.bincount(regions, weights=saliency) / np.bincount(regions)
        self.output = ByteImage(xdim, ydim, 1)
        self.output.setByteArray(means[regions].astype(np.int64))

    @staticmethod
    def invoke(img: Image) -> Image:
        return SaliencyMap().preprocess(img)
