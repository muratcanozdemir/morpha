"""Variance of centroid distance within each horizontal band."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import bands
from .VarianceOfDistanceToCentroid import VarianceOfDistanceToCentroid


class RegionalMomentsOfInertia2(Algorithm):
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
        self.output = [
            VarianceOfDistanceToCentroid.invoke(band) if not band.isEmpty(0) else 0.0
            for band in bands(self.input, self.slides)
        ]

    @staticmethod
    def invoke(img: Image, slides: int) -> list[float]:
        return RegionalMomentsOfInertia2().preprocess(img, slides)
