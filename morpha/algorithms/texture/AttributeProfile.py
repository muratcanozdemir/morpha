"""Ratios of a valuation after max-tree attribute openings and closings, filtered by the
subtractive rule.

References:

- Dalla Mura, Benediktsson, Waske and Bruzzone (2010), https://doi.org/10.1109/TGRS.2010.2048116
"""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ..mm.gray.connected.attribute.Attribute import Attribute
from ..mm.gray.connected.GMaxTreeNonIncrAttrClosing import GMaxTreeNonIncrAttrClosing
from ..mm.gray.connected.GMaxTreeNonIncrAttrOpening import GMaxTreeNonIncrAttrOpening
from ..statistical.InvariantMoment import InvariantMoment
from ..statistical.Variance import Variance

VOLUME = 0
MOMENT1 = 1
VARIANCE = 2


class AttributeProfile(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.criteria: list[Attribute] = UNSET
        self.valuation: int = UNSET
        self.inputFields = "input,criteria,valuation"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        n = len(self.criteria)
        size = n * cdim * 2
        self.output = [0.0] * size

        originalValues = [0.0] * cdim
        if self.valuation is None:
            self.valuation = VOLUME
        for c in range(cdim):
            originalValues[c] = self._valuation(self.input, c)

        for i in range(n):
            for c in range(cdim):
                tmp = GMaxTreeNonIncrAttrOpening.invoke(
                    self.input.getChannel(c),
                    self.criteria[i],
                    GMaxTreeNonIncrAttrOpening.SUBTRACTIVE,
                )
                self.output[c * n * 2 + i] = fdiv(self._valuation(tmp, 0), originalValues[c])

            for c in range(cdim):
                tmp = GMaxTreeNonIncrAttrClosing.invoke(
                    self.input.getChannel(c),
                    self.criteria[i],
                    GMaxTreeNonIncrAttrOpening.SUBTRACTIVE,
                )
                self.output[c * n * 2 + n + i] = fdiv(self._valuation(tmp, 0), originalValues[c])

    def _valuation(self, img: Image, channel: int) -> float:
        img, channel = img.getChannel(channel), 0
        if self.valuation == VOLUME:
            return Tools.volume(img, channel)
        if self.valuation == VARIANCE:
            return Variance.invoke(img)
        if self.valuation == MOMENT1:
            return InvariantMoment().preprocess(img, 1)[0]
        raise GlobalException("Invalid valuation type")

    @staticmethod
    def invoke(
        image: Image | np.ndarray, criteria: list[Attribute], valuation: int | None = None
    ) -> list[float]:
        return AttributeProfile().preprocess(image, criteria, valuation)
