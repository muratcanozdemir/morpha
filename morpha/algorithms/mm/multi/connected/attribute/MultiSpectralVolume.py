"""Sum of all values over pixels and channels at least ``threshold``."""

from __future__ import annotations

from .MultiAttribute import MultiAttribute


class MultiSpectralVolume(MultiAttribute):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def test(self, pixels, img) -> bool:
        volume = 0
        for p in pixels:
            val = img.getVXYByte(p.x, p.y)
            for c in range(len(val)):
                volume += img.getXYCByte(p.x, p.y, c)

        if volume < self.threshold:
            return False
        return True
