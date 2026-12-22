"""``Entropy`` over a scalar collapse of each multichannel pixel: its Euclidean norm divided by
``sqrt(cdim)``, rounded to the nearest of 256 grey levels.
"""

from __future__ import annotations

import math

from ......_numerics import round_half_up
from ......GlobalException import GlobalException
from ......util.Tools import Tools
from .Entropy import Entropy


class MultiEntropy(Entropy):
    def _level(self, img, p) -> int:
        norm = Tools.EuclideanNorm(img.getVXYDouble(p.x, p.y)) / math.sqrt(img.getCDim())
        # Rounded: truncating would drop a grey pixel into the bin below.
        level = round_half_up(255.0 * norm)
        if not 0 <= level <= 255:
            raise GlobalException("Pixel values are outside the byte range ([0, 1])")
        return level
