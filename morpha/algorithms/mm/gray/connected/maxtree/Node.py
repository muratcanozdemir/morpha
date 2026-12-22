"""A max-tree node. ``pixels`` holds the pixels of the whole subtree."""

from __future__ import annotations

from ......_numerics import Point


class Node:
    __slots__ = ("level", "parent", "children", "pixels")

    def __init__(self, val: int):
        self.level = val
        self.parent: Node | None = None
        self.children: list[Node] = []
        self.pixels: list[Point] = []

    def newInstance(self) -> "Node":
        n = Node(self.level)
        for child in self.children:
            n.children.append(child.newInstance())
        for point in self.pixels:
            n.pixels.append(Point(point.x, point.y))
        return n
