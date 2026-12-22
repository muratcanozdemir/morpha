"""Scale-normalised central moment ``mu_pq / mu_00^((p + q) / 2 + 1)``."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import det_pow, fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from .CentralMoment import CentralMoment
from .Moment import Moment


class SpatialMoment(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.momentX: int = UNSET
        self.momentY: int = UNSET
        self.inputFields = "input, momentX, momentY"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.momentX + self.momentY < 2:
            raise GlobalException("momentX + momentY must be at least 2")
        cdim = self.input.getCDim()

        self.output = [0.0] * cdim

        muXY = CentralMoment.invoke(self.input, self.momentX, self.momentY)
        m00 = Moment.invoke(self.input, 0, 0)
        alpha = (self.momentX + self.momentY) / 2.0 + 1.0
        for c in range(cdim):
            m00[c] = det_pow(m00[c], alpha)
            self.output[c] = fdiv(muXY[c], m00[c])

    @staticmethod
    def invoke(input: Image | np.ndarray, momentX: int, momentY: int) -> list[float]:
        requireForeground(input)
        return SpatialMoment().preprocess(input, momentX, momentY)
