"""Bit-interleaved (Morton-style) ordering of an RGB triple: compares the most
significant bit of all three channels, then the next, and so on.
"""

from __future__ import annotations

from ..._numerics import round_half_up, ushr32, wrap_int32
from .AlgebraicOrdering import AlgebraicOrdering


class BitMix(AlgebraicOrdering):
    def __init__(self):
        self.p1 = [0, 0, 0]
        self.p2 = [0, 0, 0]
        self.s1 = [[0] * 8 for _ in range(3)]
        self.s2 = [[0] * 8 for _ in range(3)]

    def compare(self, v1, v2) -> int:
        self._requireChannels(v1, 3)
        for i in range(3):
            self.p1[i] = wrap_int32(round_half_up(v1[i] * 255.0))
            self.p2[i] = wrap_int32(round_half_up(v2[i] * 255.0))

        for i in range(3):
            tmp = self.p1[i]
            for j in range(7, -1, -1):
                self.s1[i][7 - j] = tmp & 0x1
                tmp = ushr32(tmp, 1)
            tmp = self.p2[i]
            for j in range(7, -1, -1):
                self.s2[i][7 - j] = tmp & 0x1
                tmp = ushr32(tmp, 1)

        for i in range(8):
            for ch in range(3):
                a = self.s1[ch][7 - i]
                b = self.s2[ch][7 - i]
                if a > b:
                    return 1
                if a < b:
                    return -1
        return 0
