from __future__ import annotations

from ...GlobalException import GlobalException
from ..Tools import Tools
from .AlgebraicOrdering import AlgebraicOrdering


class CustomLexico(AlgebraicOrdering):
    """Lexicographic order over an explicit channel priority."""

    def __init__(self, channelOrder):
        """CustomLexico(channelNumber) -> identity order, or
        CustomLexico(channelOrder) -> the given permutation."""
        if isinstance(channelOrder, int):
            self.cOrder = list(range(channelOrder))
        else:
            self.cOrder = list(channelOrder)
        if sorted(self.cOrder) != list(range(len(self.cOrder))):
            raise GlobalException(
                f"channelOrder must hold each channel from 0 once, got {self.cOrder}"
            )

    def compare(self, v1, v2) -> int:
        self._requireChannels(v1, len(self.cOrder))
        for i in range(len(v1)):
            tmp = Tools.cmpr(v1[self.cOrder[i]], v2[self.cOrder[i]])
            if tmp != 0:
                return tmp
        return 0
