"""Passes zones whose summed per-pixel, per-channel byte value (across every pixel and every
band) reaches ``threshold``.
"""

from __future__ import annotations

from .MultiAttribute import MultiAttribute


class MultiSpectralVolume(MultiAttribute):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def test(self, pixels, img) -> bool:
        volume = 0
        n = pixels.getHead()
        while n is not None:
            p = n.getDatum()

            val = img.getVXYByte(p.x, p.y)
            for c in range(len(val)):
                volume += img.getXYCByte(p.x, p.y, c)
            n = n.getNext()

        if volume < self.threshold:
            return False
        return True
