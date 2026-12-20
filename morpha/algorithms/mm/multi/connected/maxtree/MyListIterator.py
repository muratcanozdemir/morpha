from __future__ import annotations

import sys

from .MyList import MyList
from .MyListNode import MyListNode


class MyListIterator:
    def __init__(self, myList: MyList):
        self.mylist = myList
        self.current: MyListNode | None = myList.getHead()

    def hasNext(self) -> bool:
        return self.current is not None

    def next(self):
        if self.hasNext():
            result = self.current.getDatum()
            self.current = self.current.next
            return result
        return None

    def remove(self) -> None:
        print("MyListIterator does not support removal, yet.", file=sys.stderr)
