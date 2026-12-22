"""Area opening by threshold decomposition.

References:

- Vincent (1994), https://doi.org/10.1007/978-3-662-03039-4_13
"""

from __future__ import annotations

import numpy as np

from ..... import _accel
from ....._validate import grayLevels
from .....Algorithm import Algorithm
from .....Image import Image
from ....hierarchy.MaxTree import MaxTree
from ....segmentation.Threshold import Threshold
from ...binary.attribute.BAreaOpening import BAreaOpening

_BYTE_TO_DOUBLE = 0.00392156862745098


def areaFilter(image: Image, area: int, levels: int, closing: bool) -> Image:
    """Area opening or closing on ``levels`` levels, through each channel's max-tree."""
    shape = (image.getYDim(), image.getXDim(), image.getCDim())
    values = grayLevels(image, levels).reshape(shape)
    if closing:
        values = levels - 1 - values
    out = np.zeros(shape, dtype=np.int64)
    for c in range(shape[2]):
        tree = MaxTree.invoke(values[:, :, c].astype(np.int32))
        out[:, :, c] = tree.reconstruct(tree.area() >= area).to_numpy()
    if closing:
        out = levels - 1 - out
    output = image.newInstance(False)
    output.setDoubleArray(out.reshape(-1) / (levels - 1))
    return output


class GAreaOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.input: Image | None = None
        self.area: int | None = None
        self.output: Image | None = None
        self.inputFields = "input, area"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.levels != 256:
            self.output = areaFilter(self.input, self.area, self.levels, closing=False)
            return
        self.output = self.input.newInstance(False)
        cdim = self.output.getCDim()
        # The whole image always remains, so no area above its own removes more.
        area = min(self.area, self.output.getXDim() * self.output.getYDim())
        out = np.zeros(self.output.size(), dtype=np.int64).reshape(-1, cdim)
        for c in range(cdim):
            channel = self.input.getChannel(c)
            if _accel.native is not None and type(area) is int:
                out[:, c] = self._channelNative(channel, area)
                continue
            for t in range(256):
                stack = Threshold.invoke(channel, _BYTE_TO_DOUBLE * t)
                stack = BAreaOpening.invoke(stack, area)
                out[stack.getBooleanArray(), c] = t
        self.output.setByteArray(out.reshape(-1))

    def _channelNative(self, channel: Image, area: int) -> np.ndarray:
        """The loop over thresholds in Rust (``src/area.rs``)."""
        xdim, ydim = channel.getXDim(), channel.getYDim()
        values = channel.getDoubleArray()
        levels = np.zeros(values.size, dtype="<u2")
        for t in range(256):
            levels += (values - _BYTE_TO_DOUBLE * t) >= -1.0e-8  # as Threshold compares
        result = _accel.native.gray_area_opening(
            levels.tobytes(), xdim, ydim, _accel.clamp_i64(area)
        )
        return np.frombuffer(result, dtype=np.uint8)

    @staticmethod
    def invoke(image: Image, area: int, levels: int = 256) -> Image:
        algorithm = GAreaOpening()
        algorithm.levels = levels
        return algorithm.preprocess(image, area)
