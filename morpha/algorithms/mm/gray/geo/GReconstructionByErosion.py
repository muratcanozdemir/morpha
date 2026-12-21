"""Geodesic erosion repeated until stable."""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Equal import Equal
from ....arithmetic.Maximum import Maximum
from .GGeodesicErosion import GGeodesicErosion


class GReconstructionByErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image | None = None
        self.mask: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "inputImage,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        # The first marker must lie on the right side of the mask, as the later ones do.
        self.output = Maximum.invoke(self.inputImage, self.mask)
        while True:
            tmp = self.output
            self.output = GGeodesicErosion.invoke(tmp, self.se, self.mask)
            if Equal.invoke(tmp, self.output):
                break

    @staticmethod
    def invoke(image: Image, se: FlatSE, mask: Image) -> Image:
        return GReconstructionByErosion().preprocess(image, se, mask)
