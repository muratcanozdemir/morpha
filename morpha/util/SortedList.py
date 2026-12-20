"""A list that keeps itself ordered by inserting each element at the first position where the
comparator returns negative — an insertion sort spread across the adds.

 ``insert`` is a no-op.
"""

from __future__ import annotations


class SortedList(list):
    def __init__(self, comparator):
        """`comparator` is a two-argument function returning <0, 0 or >0."""
        super().__init__()
        self.comparator = comparator

    def insert(self, index: int, element) -> None:
        ...

    def add(self, o) -> bool:
        i = 0
        found = False
        while not found and i < len(self):
            found = self.comparator(o, self[i]) < 0
            if not found:
                i += 1
        super().insert(i, o)
        return True

    def append(self, o) -> None:
        """Alias for :meth:`add`, so ordinary list usage stays sorted."""
        self.add(o)

    def size(self) -> int:
        return len(self)

    def get(self, i: int):
        return self[i]
