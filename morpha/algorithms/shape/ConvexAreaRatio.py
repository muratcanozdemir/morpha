"""``(hull area - area) / hull area``."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..geometric.ConvexHull import ConvexHull


class ConvexAreaRatio(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        area = float(np.count_nonzero(self.input.getBooleanArray()))
        hull = float(np.count_nonzero(ConvexHull.invoke(self.input, True).getBooleanArray()))
        self.output = fdiv(hull - area, hull)

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        requireForeground(img)
        return ConvexAreaRatio().preprocess(img)
