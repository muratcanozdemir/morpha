"""The 32 Zernike moments of orders 3 to 10.

References:

- Teague (1980), https://doi.org/10.1364/JOSA.70.000920
"""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireForeground
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..statistical.ZernikeMoment import ZernikeMoment

ORDERS = [(n, m) for n in range(3, 11) for m in range(n % 2, n + 1, 2)]


class ZernikeMoments(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        self.output = [ZernikeMoment.invoke(self.input, n, m) for n, m in ORDERS]

    @staticmethod
    def invoke(img: Image | np.ndarray) -> list[float]:
        requireForeground(img)
        return ZernikeMoments().preprocess(img)
