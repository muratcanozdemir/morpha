"""``SaliencyMap`` with a tighter quasi-flat zone tolerance."""

from __future__ import annotations

from ...Image import Image
from .SaliencyMap import SaliencyMap


class SaliencyMapSlow(SaliencyMap):
    alpha = 25

    @staticmethod
    def invoke(img: Image) -> Image:
        return SaliencyMapSlow().preprocess(img)
