"""Attribute opening for an increasing criterion."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from ._filter import MAX, filter_tree
from .attribute.MultiAttribute import MultiAttribute
from .maxtree.MultivariateMaxTree import MultivariateMaxTree


class MMaxTreeIncrAttrOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.crit: MultiAttribute | None = None
        self.vo: AlgebraicOrdering | None = None
        self.output: Image | None = None
        self.inputFields = "input, crit, vo"
        self.outputFields = "output"

    def execute(self) -> None:
        root = MultivariateMaxTree.invoke(self.input, self.vo)
        root = filter_tree(root, self.crit, self.input, MAX)
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        self.output = MultivariateMaxTree.tree2Image(root, xdim, ydim, cdim)

    @staticmethod
    def invoke(image: Image, c: MultiAttribute, vo: AlgebraicOrdering) -> Image:
        return MMaxTreeIncrAttrOpening().preprocess(image, c, vo)
