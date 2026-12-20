"""Fraction of the shape area in each of ``slides`` horizontal bands."""

from __future__ import annotations

from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ._util import bands


class AreaWidthFactor(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.slides: int | None = None
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        area = Tools.volume(self.input, 0)
        self.output = [fdiv(Tools.volume(band, 0), area) for band in bands(self.input, self.slides)]

    @staticmethod
    def invoke(img: Image, slides: int) -> list[float]:
        requireForeground(img)
        return AreaWidthFactor().preprocess(img, slides)
