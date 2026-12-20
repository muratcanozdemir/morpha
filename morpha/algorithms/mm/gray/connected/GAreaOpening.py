"""Area opening by threshold decomposition.

References:

- Vincent (1994), https://doi.org/10.1007/978-3-662-03039-4_13
"""

from __future__ import annotations

import numpy as np

from ..... import _accel
from .....Algorithm import Algorithm
from .....Image import Image
from ....segmentation.Threshold import Threshold
from ...binary.attribute.BAreaOpening import BAreaOpening

_BYTE_TO_DOUBLE = 0.00392156862745098


class GAreaOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.area: int | None = None
        self.output: Image | None = None
        self.inputFields = "input, area"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(False)
        cdim = self.output.getCDim()
        out = np.zeros(self.output.size(), dtype=np.int64).reshape(-1, cdim)
        for c in range(cdim):
            channel = self.input.getChannel(c)
            if _accel.native is not None and type(self.area) is int:
                out[:, c] = self._channelNative(channel)
                continue
            for t in range(256):
                stack = Threshold.invoke(channel, _BYTE_TO_DOUBLE * t)
                stack = BAreaOpening.invoke(stack, self.area)
                out[stack.getBooleanArray(), c] = t
        self.output.setByteArray(out.reshape(-1))

    def _channelNative(self, channel: Image) -> np.ndarray:
        """The loop over thresholds in Rust (``src/area.rs``)."""
        xdim, ydim = channel.getXDim(), channel.getYDim()
        values = channel.getDoubleArray()
        levels = np.zeros(values.size, dtype="<u2")
        for t in range(256):
            levels += (values - _BYTE_TO_DOUBLE * t) >= -1.0e-8  # as Threshold compares
        result = _accel.native.gray_area_opening(
            levels.tobytes(), xdim, ydim, _accel.clamp_i64(self.area)
        )
        return np.frombuffer(result, dtype=np.uint8)

    @staticmethod
    def invoke(image: Image, area: int) -> Image:
        return GAreaOpening().preprocess(image, area)
