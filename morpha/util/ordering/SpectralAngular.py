from __future__ import annotations

from ..Distance import Distance
from ..Tools import Tools
from .AlgebraicOrdering import AlgebraicOrdering
from .Lexico import Lexico


class SpectralAngular(AlgebraicOrdering):
    """Order by spectral angle from a reference vector, ties broken by Lexico.

    The vectors compared must have as many channels as ``ref``; a zero vector, which has no
    direction, counts as aligned with it.
    """

    def __init__(self, ref=(1.0, 1.0, 1.0)):
        self.lex = Lexico()
        self.ref = list(ref)

    def compare(self, v1, v2) -> int:
        self._requireChannels(v1, len(self.ref))
        tmp = Tools.cmpr(self._angle(v1), self._angle(v2))
        return tmp if tmp != 0 else self.lex.compare(v1, v2)

    def _angle(self, v) -> float:
        # A zero vector has no direction: treat it as aligned with the reference.
        return Distance.spectralAngleDistance(v, self.ref) if any(v) else 0.0
