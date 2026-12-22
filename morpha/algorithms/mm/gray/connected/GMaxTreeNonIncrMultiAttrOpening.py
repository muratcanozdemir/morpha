"""Max-rule attribute opening with the tree built on one channel."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .attribute.Attribute import Attribute
from .maxtree.MaxTree import MaxTree
from .maxtree.Node import Node


class GMaxTreeNonIncrMultiAttrOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.channel: int | None = None
        self.crit: Attribute | None = None
        self.output: Image | None = None
        self.inputFields = "input, channel, crit"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MaxTree.invoke(self.input.getChannel(self.channel))
        if root is None:
            raise GlobalException("The component tree is empty")

        # The root is the whole image and always remains.
        root.children = [n for n in map(self._maxRule, root.children) if n is not None]

        self.output = MaxTree.tree2Image(root, self.input.getXDim(), self.input.getYDim())

    def _maxRule(self, node: Node) -> Node | None:
        if node.children:
            node.children = [
                kept
                for kept in (self._maxRule(child) for child in node.children)
                if kept is not None
            ]
        if not node.children:
            if not self.crit.test(node.pixels, self.input):
                return None
        return node

    @staticmethod
    def invoke(image: Image, channel: int, c: Attribute) -> Image:
        return GMaxTreeNonIncrMultiAttrOpening().preprocess(image, channel, c)
