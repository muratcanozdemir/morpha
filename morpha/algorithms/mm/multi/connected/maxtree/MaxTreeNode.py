"""A node; ``pixels`` holds only the pixels of its own flat component."""

from __future__ import annotations


class MaxTreeNode:
    __slots__ = ("level", "value", "parent", "children", "pixels")

    def __init__(self, level: int, value=None):
        self.level = level
        self.value = value
        self.parent: MaxTreeNode | None = None
        self.children: list[MaxTreeNode] = []
        self.pixels: list = []
