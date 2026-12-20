"""Zero the flat zones whose area lies outside ``[llimit, ulimit]``."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..flatzones.gray.GrayFZ2 import GrayFZ2


class AreaLimits(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.ulimit: int | None = None
        self.llimit: int | None = None
        self.input: Image | None = None
        self.inputFields = "input, ulimit, llimit"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        self.output = self.input.newInstance(True)

        qfz = GrayFZ2.invoke(self.input)
        for tmp in qfz:
            if len(tmp) > self.ulimit or len(tmp) < self.llimit:
                for p in tmp:
                    self.output.setXYByte(p.x, p.y, 0)

    @staticmethod
    def invoke(input: Image, ulimit: int, llimit: int) -> Image:
        return AreaLimits().preprocess(input, ulimit, llimit)
