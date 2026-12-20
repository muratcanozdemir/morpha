"""Standard deviation across channels of the channel means, on a 0-255 scale, at least
``threshold``.
"""

from __future__ import annotations

import math

from .MultiAttribute import MultiAttribute


class MultiSdev2(MultiAttribute):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def test(self, pixels, img) -> bool:
        mean = [0.0] * img.getCDim()
        sdev = 0.0
        for p in pixels:
            for c in range(len(mean)):
                mean[c] += img.getXYCDouble(p.x, p.y, c)

        for c in range(len(mean)):
            mean[c] /= len(pixels)

        interDimensionMean = 0.0
        for c in range(len(mean)):
            interDimensionMean += mean[c]

        interDimensionMean /= len(mean)

        for c in range(len(mean)):
            sdev += (interDimensionMean - mean[c]) * (interDimensionMean - mean[c])

        sdev /= len(mean)

        sdev = math.sqrt(sdev)

        sdev *= 255.0
        if sdev < self.threshold:
            return False
        return True
