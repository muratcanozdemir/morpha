"""Same measure as ``AreaWidthFactor``."""

from __future__ import annotations

from ...Image import Image
from .AreaWidthFactor import AreaWidthFactor


class NormalizedWidthFactor(AreaWidthFactor):
    @staticmethod
    def invoke(img: Image, slides: int) -> list[float]:
        return NormalizedWidthFactor().preprocess(img, slides)
