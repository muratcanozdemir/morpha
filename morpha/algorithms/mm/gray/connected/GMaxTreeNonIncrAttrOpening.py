"""Attribute opening via max-tree pruning for a *non-increasing* (non-monotone) predicate,
where -- unlike ``GMaxTreeIncrAttrOpening`` -- a failing node's descendants might still
pass, so whole-subtree pruning isn't safe. Three distinct restructuring strategies:

- ``DIRECT``: drop a failing node but reparent its children onto its own
  parent, splicing it out of the tree rather than removing its subtree.
- ``MIN``: drop a failing node and its entire subtree (same shape as
  ``GMaxTreeIncrAttrOpening``, just applied without the increasing-predicate
  justification).
- ``MAX`` (the default): post-order leaf pruning that cascades upward -- a
  leaf is dropped if it fails; an internal node is then evaluated the same
  way once *all* of its children have been pruned away, so failure
  propagates up through chains of now-childless ancestors.

Python has no equivalent mid-iteration removal-by-reference.

``test_connected_golden.py``
special-cases this row accordingly.
"""

from __future__ import annotations

import traceback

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
        self.input: Image | None = None
        self.crit: Attribute | None = None
        self.output: Image | None = None
        self.filteringStrategy: int | None = None
        self.inputFields = "input, crit, filteringStrategy"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MaxTree.invoke(self.input)
        if root is None:
            raise GlobalException("Tree is null..WTF")

        if self.filteringStrategy is None:
            self.filteringStrategy = MAX

        if self.filteringStrategy == DIRECT:
            if not self.crit.test(root.pixels, self.input):
                root = None
            else:
                self._directNode(root)
        elif self.filteringStrategy == MIN:
            if not self.crit.test(root.pixels, self.input):
                root = None
            else:
                self._minRuleNode(root)
        elif self.filteringStrategy == MAX:
            root = self._maxRule(root)
        else:
            raise GlobalException("Invalid filtering strategy")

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

    def _minRuleNode(self, node: Node) -> None:
        node.children = [n for n in node.children if self.crit.test(n.pixels, self.input)]
        for n in node.children:
            self._minRuleNode(n)

    def _directNode(self, node: Node) -> None:
        new_children = []
        for n in node.children:
            if not self.crit.test(n.pixels, self.input):
                new_children.extend(n.children)
                for m in n.children:
                    m.parent = node
            else:
                new_children.append(n)
        node.children = new_children
        for n in node.children:
            self._directNode(n)

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(image: Image, c: Attribute, filteringStrategy: int | None = None) -> Image | None:
        try:
            return GMaxTreeNonIncrAttrOpening().preprocess(image, c, filteringStrategy)
        except GlobalException:
            traceback.print_exc()
        return None
