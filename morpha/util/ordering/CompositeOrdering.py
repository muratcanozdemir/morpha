from __future__ import annotations

from ...GlobalException import GlobalException
from .AlgebraicOrdering import AlgebraicOrdering


class CompositeOrdering(AlgebraicOrdering):
    """Majority vote over exactly three sub-orderings."""

    def __init__(self, ors):
        if len(ors) != 3:
            raise GlobalException(f"CompositeOrdering takes three orderings, got {len(ors)}")
        self.ors = ors

    def compare(self, v1, v2) -> int:
        tmp0 = self.ors[0].compare(v1, v2)
        tmp1 = self.ors[1].compare(v1, v2)
        tmp2 = self.ors[2].compare(v1, v2)

        total = tmp0 + tmp1 + tmp2
        if total:
            return 1 if total > 0 else -1
        # All tied, or one each way and one tie: the first with an opinion decides.
        if tmp0 != 0:
            return tmp0
        if tmp1 != 0:
            return tmp1
        return tmp2
