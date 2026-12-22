"""``InvariantMoment`` over the Euclidean norm of each multichannel pixel."""

from __future__ import annotations

from ......util.Tools import Tools
from .InvariantMoment import InvariantMoment


class MultiInvariantMoment(InvariantMoment):
    def _value(self, img, p) -> float:
        return Tools.EuclideanNorm(img.getVXYDouble(p.x, p.y))
