"""Alias of ``ColorQFZRGBMarginal``."""

from __future__ import annotations

from ....Image import Image
from .ColorQFZRGBMarginal import ColorQFZRGBMarginal


class ColorQFZSoille(ColorQFZRGBMarginal):
    @staticmethod
    def invoke(img: Image, alpha, omega) -> Image:
        return ColorQFZSoille().preprocess(img, alpha, omega)
