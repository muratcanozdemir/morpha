"""Grey-level path opening by threshold decomposition.

References:

- Heijmans, Buckley and Talbot (2005), https://doi.org/10.1007/s10851-005-4885-3
"""

from __future__ import annotations

import numpy as np

from .....Algorithm import Algorithm
from .....Image import Image
from ....segmentation.Threshold import Threshold
from ...binary.path.BPathOpening import BPathOpening

_BYTE_TO_DOUBLE = 0.00392156862745098


class GPathOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.length: int | None = None
        self.inputFields = "input,length"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        self.output.fill(0)
        # Threshold decomposition: the highest level at which a pixel survives wins.
        out = np.zeros(self.output.size(), dtype=np.int64)
        for t in range(1, 256):
            stackLevel = Threshold.invoke(self.input, _BYTE_TO_DOUBLE * t)

            stackLevel = BPathOpening.invoke(stackLevel, self.length)
            mask = stackLevel.getBooleanArray()
            out[mask] = t
        self.output.setByteArray(out)

    @staticmethod
    def invoke(image: Image, length: int) -> Image:
        return GPathOpening().preprocess(image, length)
