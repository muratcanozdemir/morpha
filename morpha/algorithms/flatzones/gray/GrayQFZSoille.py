"""Alias of ``GrayQFZ``."""

from __future__ import annotations

from ....Image import Image
from .GrayQFZ import GrayQFZ


class GrayQFZSoille(GrayQFZ):
    @staticmethod
    def invoke(img: Image, alpha, omega) -> Image:
        return GrayQFZSoille().preprocess(img, alpha, omega)
