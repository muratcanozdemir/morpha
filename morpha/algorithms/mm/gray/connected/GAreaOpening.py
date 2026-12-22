"""Area opening by threshold decomposition.

References:

- Vincent (1994), https://doi.org/10.1007/978-3-662-03039-4_13
"""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from ..... import _accel
from ....._validate import grayLevels, requireNoNaN
from .....Algorithm import Algorithm
from .....BooleanImage import BooleanImage
from .....Image import Image
from ....hierarchy.MaxTree import MaxTree
from ...binary.attribute.BAreaOpening import BAreaOpening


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
        self.input: Image = UNSET
        self.area: int = UNSET
        self.output: Image = UNSET
        self.inputFields = "input, area"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.levels != 256:
            self.output = areaFilter(self.input, self.area, self.levels, closing=False)
            return
        requireNoNaN(self.input)
        values = grayLevels(self.input, 256)
        self.output = self.input.newInstance(False)
        xdim, ydim, cdim = self.output.getXDim(), self.output.getYDim(), self.output.getCDim()
        # The whole image always remains, so no area above its own removes more.
        area = min(self.area, xdim * ydim)
        values = values.reshape(-1, cdim)
        out = np.zeros_like(values)
        for c in range(cdim):
            if _accel.native is not None and type(area) is int:
                out[:, c] = self._channelNative(values[:, c], xdim, ydim, area)
                continue
            stack = BooleanImage(xdim, ydim, 1)
            for t in range(256):
                stack.setBooleanArray(values[:, c] >= t)
                out[BAreaOpening.invoke(stack, area).getBooleanArray(), c] = t
        self.output.setByteArray(out.reshape(-1))

    def _channelNative(self, values: np.ndarray, xdim: int, ydim: int, area: int) -> np.ndarray:
        """The loop over thresholds in Rust (``src/area.rs``)."""
        assert _accel.native is not None
        counts = (values + 1).astype("<u2")  # the number of thresholds each pixel reaches
        result = _accel.native.gray_area_opening(
            counts.tobytes(), xdim, ydim, _accel.clamp_i64(area)
        )
        return np.frombuffer(result, dtype=np.uint8)

    @staticmethod
    def invoke(image: AnyImage, area: int, levels: int = 256) -> AnyImage:
        algorithm = GAreaOpening()
        algorithm.levels = levels
        return algorithm.preprocess(image, area)
