"""``(hull area - area) / hull area``."""

from __future__ import annotations

import numpy as np

from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..geometric.ConvexHull import ConvexHull


class ConvexAreaRatio(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        area = float(np.count_nonzero(self.input.getBooleanArray()))
        hull = float(np.count_nonzero(ConvexHull.invoke(self.input, True).getBooleanArray()))
        self.output = fdiv(hull - area, hull)

    @staticmethod
    def invoke(img: Image) -> float:
        requireForeground(img)
        return ConvexAreaRatio().preprocess(img)
