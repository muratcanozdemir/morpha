"""Hu's seven moment invariants (orders 1 to 7) and the third-order skew invariant (8).

References:

- Hu (1962), https://doi.org/10.1109/TIT.1962.1057692, orders 1 to 7
- Flusser (2000), https://doi.org/10.1016/S0031-3203(99)00127-2, order 8
"""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireForeground
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from .SpatialMoment import SpatialMoment


class InvariantMoment(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.order: int = UNSET
        self.inputFields = "input, order"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.order < 1 or self.order > 8:
            raise GlobalException("The order must be in [1, 8]")
        cdim = self.input.getCDim()

        self.output = [0.0] * cdim

        sm = SpatialMoment.invoke

        if self.order == 1:
            n20 = sm(self.input, 2, 0)
            n02 = sm(self.input, 0, 2)
            for c in range(cdim):
                self.output[c] = n20[c] + n02[c]

        elif self.order == 2:
            n20 = sm(self.input, 2, 0)
            n02 = sm(self.input, 0, 2)
            n11 = sm(self.input, 1, 1)
            for c in range(cdim):
                self.output[c] = (n20[c] - n02[c]) * (n20[c] - n02[c]) + 4.0 * n11[c] * n11[c]

        elif self.order == 3:
            n30 = sm(self.input, 3, 0)
            n03 = sm(self.input, 0, 3)
            n21 = sm(self.input, 2, 1)
            n12 = sm(self.input, 1, 2)
            for c in range(cdim):
                self.output[c] = (n30[c] - 3.0 * n12[c]) * (n30[c] - 3.0 * n12[c]) + (
                    3.0 * n21[c] - n03[c]
                ) * (3.0 * n21[c] - n03[c])

        elif self.order == 4:
            n30 = sm(self.input, 3, 0)
            n03 = sm(self.input, 0, 3)
            n21 = sm(self.input, 2, 1)
            n12 = sm(self.input, 1, 2)
            for c in range(cdim):
                self.output[c] = (n30[c] + n12[c]) * (n30[c] + n12[c]) + (n03[c] + n21[c]) * (
                    n03[c] + n21[c]
                )

        elif self.order == 5:
            n30 = sm(self.input, 3, 0)
            n03 = sm(self.input, 0, 3)
            n21 = sm(self.input, 2, 1)
            n12 = sm(self.input, 1, 2)
            for c in range(cdim):
                self.output[c] = (n30[c] - 3.0 * n12[c]) * (n30[c] + n12[c]) * (
                    (n30[c] + n12[c]) * (n30[c] + n12[c])
                    - 3.0 * (n21[c] + n03[c]) * (n21[c] + n03[c])
                ) + (3.0 * n21[c] - n03[c]) * (n21[c] + n03[c]) * (
                    3.0 * (n30[c] + n12[c]) * (n30[c] + n12[c])
                    - (n21[c] + n03[c]) * (n21[c] + n03[c])
                )

        elif self.order == 6:
            n30 = sm(self.input, 3, 0)
            n03 = sm(self.input, 0, 3)
            n21 = sm(self.input, 2, 1)
            n12 = sm(self.input, 1, 2)
            n20 = sm(self.input, 2, 0)
            n02 = sm(self.input, 0, 2)
            n11 = sm(self.input, 1, 1)
            for c in range(cdim):
                self.output[c] = (n20[c] - n02[c]) * (
                    (n30[c] + n12[c]) * (n30[c] + n12[c]) - (n21[c] + n03[c]) * (n21[c] + n03[c])
                ) + 4.0 * n11[c] * (n30[c] + n12[c]) * (n21[c] + n03[c])

        elif self.order == 7:
            n30 = sm(self.input, 3, 0)
            n03 = sm(self.input, 0, 3)
            n21 = sm(self.input, 2, 1)
            n12 = sm(self.input, 1, 2)
            for c in range(cdim):
                self.output[c] = (3.0 * n21[c] - n03[c]) * (n30[c] + n12[c]) * (
                    (n30[c] + n12[c]) * (n30[c] + n12[c])
                    - 3.0 * (n21[c] + n03[c]) * (n21[c] + n03[c])
                ) - (n30[c] - 3.0 * n12[c]) * (n21[c] + n03[c]) * (
                    3.0 * (n30[c] + n12[c]) * (n30[c] + n12[c])
                    - (n21[c] + n03[c]) * (n21[c] + n03[c])
                )

        elif self.order == 8:
            n30 = sm(self.input, 3, 0)
            n03 = sm(self.input, 0, 3)
            n21 = sm(self.input, 2, 1)
            n12 = sm(self.input, 1, 2)
            n20 = sm(self.input, 2, 0)
            n02 = sm(self.input, 0, 2)
            n11 = sm(self.input, 1, 1)
            for c in range(cdim):
                self.output[c] = n11[c] * (
                    (n30[c] + n12[c]) * (n30[c] + n12[c]) - (n03[c] + n21[c]) * (n03[c] + n21[c])
                ) - (n20[c] - n02[c]) * (n30[c] + n12[c]) * (n03[c] + n21[c])

        else:
            raise GlobalException("Unreachable order")

    @staticmethod
    def invoke(input: Image | np.ndarray, order: int) -> list[float]:
        requireForeground(input)
        return InvariantMoment().preprocess(input, order)
