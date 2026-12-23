"""Raw moment ``sum((x + 1)^p (y + 1)^q f(x, y))`` of each channel."""

from __future__ import annotations

import numpy as np

from ..._validate import requireAtLeast
from ..._typing import UNSET
from ..._numerics import det_pow_arr
from ...Algorithm import Algorithm
from ...Image import Image


def _momentAllChannels(input: Image, momentX: int, momentY: int) -> list[float]:
    xdim = input.getXDim()
    ydim = input.getYDim()
    cdim = input.getCDim()

    if xdim == 0 or ydim == 0:
        return [0.0] * cdim

    x = np.arange(xdim, dtype=np.float64).reshape(-1, 1)
    y = np.arange(ydim, dtype=np.float64).reshape(1, -1)
    weight = det_pow_arr(x + 1, momentX) * det_pow_arr(y + 1, momentY)  # shape (xdim, ydim)

    arr = input.getDoubleArray().reshape(ydim, xdim, cdim).transpose(1, 0, 2)

    output = []
    for c in range(cdim):
        term = weight * arr[..., c]
        flat = term.reshape(-1)
        output.append(float(np.cumsum(flat)[-1]) if flat.size else 0.0)
    return output


class Moment(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.momentX: int = UNSET
        self.momentY: int = UNSET
        self.inputFields = "input, momentX, momentY"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("momentX", self.momentX, 0)
        requireAtLeast("momentY", self.momentY, 0)
        self.output = _momentAllChannels(self.input, self.momentX, self.momentY)

    @staticmethod
    def invoke(input: Image | np.ndarray, momentX: int, momentY: int) -> list[float]:
        return Moment().preprocess(input, momentX, momentY)
