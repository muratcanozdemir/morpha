"""Lexicographic order from the last channel to the first."""

from __future__ import annotations

from ..Tools import Tools
from .AlgebraicOrdering import AlgebraicOrdering


class ReverseLexico(AlgebraicOrdering):
    def compare(self, v1, v2) -> int:
        for i in range(len(v1) - 1, -1, -1):
            tmp = Tools.cmpr(v1[i], v2[i])
            if tmp != 0:
                return tmp
        return 0
