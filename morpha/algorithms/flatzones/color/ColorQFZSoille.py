"""Alias of ``ColorQFZRGBMarginal``."""

from __future__ import annotations

from ....Image import Image
from .ColorQFZRGBMarginal import ColorQFZRGBMarginal


class ColorQFZSoille(ColorQFZRGBMarginal):
    @staticmethod
    def invoke(img: Image, alpha, omega, connectivity: int = 8) -> Image:
        algorithm = ColorQFZSoille()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)
