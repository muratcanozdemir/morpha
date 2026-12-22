"""Passes zones whose (base-2, via a log10 change of base) intensity-histogram entropy is at
least ``threshold``.
"""

from __future__ import annotations

from ......_numerics import det_log10
from .Attribute import Attribute


class Entropy(Attribute):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def test(self, pixels, img) -> bool:
        histo = [0.0] * 256
        for p in pixels:
            histo[self._level(img, p)] += 1.0
        for i in range(len(histo)):
            histo[i] /= len(pixels)

        base = det_log10(2.0)
        entropy = -sum(h * (det_log10(h) / base) for h in histo if h > 0.0)

        if entropy < self.threshold:
            return False
        return True

    def _level(self, img, p) -> int:
        """The histogram bin, from 0 to 255, of pixel ``p``."""
        self._requireGray(img)
        return img.getXYByte(p.x, p.y)
