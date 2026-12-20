"""Area at least ``threshold``."""

from __future__ import annotations

from .MultiAttribute import MultiAttribute


class MultiArea(MultiAttribute):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def test(self, pixels, img) -> bool:
        if len(pixels) < self.threshold:
            return False
        return True
