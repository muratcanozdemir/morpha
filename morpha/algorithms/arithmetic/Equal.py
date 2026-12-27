"""Whether two images are equal: exactly for two ``IntegerImage``s, whose neighbouring levels
are closer than ``Tools.epsilon``, and within it for the rest."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...IntegerImage import IntegerImage
from ...util.Tools import Tools


class Equal(Algorithm):
    def __init__(self):
        super().__init__()
        self.input1: Image = UNSET
        self.input2: Image = UNSET
        self.output: bool = True
        self.inputFields = "input1,input2"
        self.outputFields = "output"

    def execute(self) -> None:
        if not self.input1.hasSameDimensionsAs(self.input2):
            raise GlobalException("The arguments must have the same dimensions")

        if isinstance(self.input1, IntegerImage) and isinstance(self.input2, IntegerImage):
            self.output = bool(np.array_equal(self.input1.getIntArray(), self.input2.getIntArray()))
            return

        p1 = self.input1.getDoubleArray()
        p2 = self.input2.getDoubleArray()
        with np.errstate(invalid="ignore"):
            diff = p1 - p2
        # Infinities are equal to themselves, though their difference is NaN.
        mismatch = ~((p1 == p2) | (np.abs(diff) <= Tools.epsilon))
        if mismatch.any():
            self.output = False

    @staticmethod
    def invoke(image1: Image | np.ndarray, image2: Image | np.ndarray) -> bool:
        return Equal().preprocess(image1, image2)
