"""Count one-pixel regions."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import isSingleArray


class NumberOfSingletons(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: int = 0
        self.labels: Image = UNSET
        self.xdim = 0
        self.ydim = 0
        self.inputFields = "labels"
        self.outputFields = "output"

    def execute(self) -> None:
        self.xdim = self.labels.getXDim()
        self.ydim = self.labels.getYDim()
        cdim = self.labels.getCDim()
        if cdim != 1:
            raise GlobalException("Only single-channel label images are supported")

        self.output = int(np.count_nonzero(isSingleArray(self.labels)))

    @staticmethod
    def invoke(labels: Image | np.ndarray) -> int:
        return NumberOfSingletons().preprocess(labels)
