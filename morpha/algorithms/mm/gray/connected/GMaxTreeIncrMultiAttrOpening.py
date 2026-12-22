"""As ``GMaxTreeIncrAttrOpening``, with the tree built on one channel."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .attribute.Attribute import Attribute
from .maxtree.MaxTree import MaxTree
from .maxtree.Node import Node


class GMaxTreeIncrMultiAttrOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.channel: int = UNSET
        self.crit: Attribute = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, channel, crit"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MaxTree.invoke(self.input.getChannel(self.channel))
        # The root is the whole image and always remains.
        self._processNode(root)

        self.output = MaxTree.tree2Image(root, self.input.getChannel(self.channel))

    def _processNode(self, node: Node) -> None:
        node.children = [n for n in node.children if self.crit.test(n.pixels, self.input)]
        for n in node.children:
            self._processNode(n)

    @staticmethod
    def invoke(image: AnyImage, channel: int, c: Attribute) -> AnyImage:
        return GMaxTreeIncrMultiAttrOpening().preprocess(image, channel, c)
