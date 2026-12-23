"""Number of components after successively larger openings."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ..mm.binary.BOpening import BOpening
from .ConnectedComponents import ConnectedComponents


class MultiScaleCCCount(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[int] = UNSET
        self.input: Image = UNSET
        self.length: int = UNSET
        self.step: int = UNSET
        self.startSize: int = UNSET
        self.inputFields = "input, length, step, startSize"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")

        requireAtLeast("length", self.length, 1)
        requireAtLeast("step", self.step, 0)
        self.output = [0] * self.length

        tmp = BOpening.invoke(self.input, FlatSE.square(self.startSize))
        self.output[0] = self._getNumberOfCCs(tmp)
        for i in range(1, self.length):
            tmp = BOpening.invoke(tmp, FlatSE.square(self.startSize + self.step * i))
            self.output[i] = self._getNumberOfCCs(tmp)

    @staticmethod
    def _getNumberOfCCs(img: Image) -> int:
        CCs = ConnectedComponents.invoke(img)
        return len(CCs)

    @staticmethod
    def invoke(img: Image | np.ndarray, length: int, step: int, startSize: int) -> list[int]:
        return MultiScaleCCCount().preprocess(img, length, step, startSize)
