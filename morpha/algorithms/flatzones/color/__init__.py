"""The ``morpha.algorithms.flatzones.color`` package.

All three pre-build and sort a 256x256x256 (16,777,216-entry) RGB gamut table through a
caller-supplied ``AlgebraicOrdering`` before doing any actual zone growth -- the exact same
shape as ``mm/multi/connected/maxtree.
"""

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
