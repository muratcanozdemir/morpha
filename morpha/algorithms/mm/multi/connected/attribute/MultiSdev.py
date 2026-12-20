"""Mean distance of the pixel vectors to their mean, on a 0-255 scale, at least ``threshold``."""

from __future__ import annotations

from ......util.Distance import Distance
from .MultiAttribute import MultiAttribute


class MultiSdev(MultiAttribute):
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

        for p in pixels:
            vector = img.getVXYDouble(p.x, p.y)
            sdev += Distance.euclidean(mean, vector)

        sdev *= 255.0

        sdev /= len(pixels)
        if sdev < self.threshold:
            return False
        return True
