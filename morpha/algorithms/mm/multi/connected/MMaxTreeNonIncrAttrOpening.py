"""Attribute opening for a non-increasing criterion, with the direct, min or max rule."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .....util.ordering import AlgebraicOrdering
from ._filter import DIRECT, MAX, MIN, filter_tree
from .attribute.MultiAttribute import MultiAttribute
from .maxtree.MultivariateMaxTree import MultivariateMaxTree

SUBTRACTIVE = 1


class MMaxTreeNonIncrAttrOpening(Algorithm):
    DIRECT = DIRECT
    SUBTRACTIVE = SUBTRACTIVE
    MIN = MIN
    MAX = MAX

    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.crit: MultiAttribute | None = None
        self.vo: AlgebraicOrdering | None = None
        self.output: Image | None = None
        self.filteringStrategy: int | None = None
        self.inputFields = "input, crit, vo, filteringStrategy"
        self.outputFields = "output"

    def execute(self) -> None:
        rule = MAX if self.filteringStrategy is None else self.filteringStrategy
        if rule == SUBTRACTIVE:
            raise GlobalException("The subtractive rule is not defined for vector-valued images")
        if rule not in (DIRECT, MIN, MAX):
            raise GlobalException("Invalid filtering strategy")
        root = MultivariateMaxTree.invoke(self.input, self.vo)
        root = filter_tree(root, self.crit, self.input, rule)
        xdim, ydim, cdim = self.input.getXDim(), self.input.getYDim(), self.input.getCDim()
        self.output = MultivariateMaxTree.tree2Image(root, xdim, ydim, cdim)

    @staticmethod
    def invoke(
        image: Image,
        c: MultiAttribute,
        vo: AlgebraicOrdering,
        filteringStrategy: int | None = None,
    ) -> Image:
        return MMaxTreeNonIncrAttrOpening().preprocess(image, c, vo, filteringStrategy)
