"""Attribute opening for a non-increasing criterion, with the direct, subtractive, min or max
filtering rule. The subtractive rule is that of Urbach and Wilkinson, "Shape-only granulometries
and grey-scale shape filters" (2002); the others are Salembier et al.'s.

References:

- Salembier, Oliveras and Garrido (1998), https://doi.org/10.1109/83.663500
- Breen and Jones (1996), https://doi.org/10.1006/cviu.1996.0066
"""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .attribute.Attribute import Attribute
from .maxtree.MaxTree import MaxTree
from .maxtree.Node import Node

DIRECT = 0
SUBTRACTIVE = 1
MIN = 2
MAX = 3


class GMaxTreeNonIncrAttrOpening(Algorithm):
    DIRECT = DIRECT
    SUBTRACTIVE = SUBTRACTIVE
    MIN = MIN
    MAX = MAX

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.crit: Attribute = UNSET
        self.output: Image = UNSET
        self.filteringStrategy: int = UNSET
        self.inputFields = "input, crit, filteringStrategy"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MaxTree.invoke(self.input)
        if root is None:
            raise GlobalException("The component tree is empty")

        if self.filteringStrategy is None:
            self.filteringStrategy = MAX

        # The root is the whole image and always remains (Salembier et al.).
        if self.filteringStrategy == DIRECT:
            self._directNode(root)
        elif self.filteringStrategy == MIN:
            self._minRuleNode(root)
        elif self.filteringStrategy == SUBTRACTIVE:
            root.children = [
                kept
                for child in root.children
                for kept in self._subtractiveNode(child, root.level, 0)
            ]
            for child in root.children:
                child.parent = root
        elif self.filteringStrategy == MAX:
            root.children = [n for n in map(self._maxRule, root.children) if n is not None]
        else:
            raise GlobalException("Invalid filtering strategy")

        self.output = MaxTree.tree2Image(root, self.input)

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

    def _minRuleNode(self, node: Node) -> None:
        node.children = [n for n in node.children if self.crit.test(n.pixels, self.input)]
        for n in node.children:
            self._minRuleNode(n)

    def _directNode(self, node: Node) -> None:
        kept = []
        for child in node.children:
            self._directNode(child)
            if self.crit.test(child.pixels, self.input):
                kept.append(child)
            else:
                kept.extend(child.children)
        for child in kept:
            child.parent = node
        node.children = kept

    def _subtractiveNode(self, node: Node, level: int, drop: int) -> list[Node]:
        """The subtrees replacing ``node``, whose unfiltered parent had grey level ``level``."""
        removed = not self.crit.test(node.pixels, self.input)
        if removed:
            drop += node.level - level
        kept = []
        for child in node.children:
            kept.extend(self._subtractiveNode(child, node.level, drop))
        if removed:
            return kept
        node.level -= drop
        node.children = kept
        for child in kept:
            child.parent = node
        return [node]

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(image: AnyImage, c: Attribute, filteringStrategy: int | None = None) -> AnyImage:
        return GMaxTreeNonIncrAttrOpening().preprocess(image, c, filteringStrategy)
