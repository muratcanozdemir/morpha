"""Alias of ``GrayQFZ``."""

from __future__ import annotations

from ....Image import Image
from .GrayQFZ import GrayQFZ


class GrayQFZSoille(GrayQFZ):
    @staticmethod
    def invoke(img: Image, alpha, omega, connectivity: int = 8) -> Image:
        algorithm = GrayQFZSoille()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)
