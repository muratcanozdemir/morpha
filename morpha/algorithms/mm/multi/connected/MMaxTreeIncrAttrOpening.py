"""Attribute opening for an increasing criterion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from ._filter import MAX, filter_tree
from .attribute.MultiAttribute import MultiAttribute
from .maxtree.MultivariateMaxTree import MultivariateMaxTree


class MMaxTreeIncrAttrOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.crit: MultiAttribute = UNSET
        self.vo: AlgebraicOrdering = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, crit, vo"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MultivariateMaxTree.invoke(self.input, self.vo)
        root = filter_tree(root, self.crit, self.input, MAX)
        self.output = MultivariateMaxTree.tree2Image(root, self.input)

    @staticmethod
    def invoke(image: AnyImage, c: MultiAttribute, vo: AlgebraicOrdering) -> AnyImage:
        return MMaxTreeIncrAttrOpening().preprocess(image, c, vo)
