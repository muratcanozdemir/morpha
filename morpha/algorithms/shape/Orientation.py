"""Principal-axis angle from second-order central moments."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import det_atan2, fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..statistical.CentralMoment import CentralMoment


class Orientation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")

        m00 = CentralMoment.invoke(self.input, 0, 0)[0]
        m11 = CentralMoment.invoke(self.input, 1, 1)[0]
        m02 = CentralMoment.invoke(self.input, 0, 2)[0]
        m20 = CentralMoment.invoke(self.input, 2, 0)[0]

        self.output = 0.5 * det_atan2(fdiv(2.0 * m11, m00), fdiv(m20, m00) - fdiv(m02, m00))

    @staticmethod
    def invoke(img: Image | np.ndarray) -> float:
        requireForeground(img)
        return Orientation().preprocess(img)
