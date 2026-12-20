"""Flat zones of colour images."""

from .ColorFZRGB import ColorFZRGB
from .ColorQFZRGBMarginal import ColorQFZRGBMarginal
from .ColorQFZRGBMarginalFromMarkers import ColorQFZRGBMarginalFromMarkers
from .ColorQFZSoille import ColorQFZSoille

__all__ = [
    "ColorFZRGB",
    "ColorQFZRGBMarginal",
    "ColorQFZRGBMarginalFromMarkers",
    "ColorQFZSoille",
]
