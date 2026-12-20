"""``Entropy`` over a scalar collapse of each multichannel pixel (its Euclidean norm, rescaled
to a byte bin via the channel count).
"""

from __future__ import annotations

import math

from ......_numerics import det_log10
from ......util.Tools import Tools
from .Attribute import Attribute


class MultiEntropy(Attribute):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def test(self, pixels, img) -> bool:
        histo = [0.0] * 256
        for p in pixels:
            pixelVal = int(
                255.0 * Tools.EuclideanNorm(img.getVXYDouble(p.x, p.y)) / math.sqrt(img.getCDim())
            )
            histo[pixelVal] += 1.0
        for i in range(len(histo)):
            histo[i] /= len(pixels)

        base = det_log10(2.0)
        entropy = -sum(h * (det_log10(h) / base) for h in histo if h > 0.0)

        if entropy < self.threshold:
            return False
        return True
