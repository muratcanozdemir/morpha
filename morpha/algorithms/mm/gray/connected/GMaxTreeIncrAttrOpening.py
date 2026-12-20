"""Attribute opening for an increasing criterion.

References:

- Breen and Jones (1996), https://doi.org/10.1006/cviu.1996.0066
"""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .attribute.Attribute import Attribute
from .maxtree.MaxTree import MaxTree
from .maxtree.Node import Node


class GMaxTreeIncrAttrOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.crit: Attribute | None = None
        self.output: Image | None = None
        self.inputFields = "input, crit"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MaxTree.invoke(self.input)
        if not self.crit.test(root.pixels, self.input):
            root = None
        else:
            self._processNode(root)

        self.output = MaxTree.tree2Image(root, self.input.getXDim(), self.input.getYDim())

    def _processNode(self, node: Node) -> None:
        node.children = [n for n in node.children if self.crit.test(n.pixels, self.input)]
        for n in node.children:
            self._processNode(n)

    @staticmethod
    def invoke(image: Image, c: Attribute) -> Image:
        return GMaxTreeIncrAttrOpening().preprocess(image, c)
