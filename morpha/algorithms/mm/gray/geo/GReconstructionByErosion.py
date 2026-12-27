"""Geodesic erosion repeated until stable."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import requireNoNaN
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Maximum import Maximum
from ....arithmetic.Minimum import Minimum
from ..._iterate import untilStable
from .GGeodesicErosion import GGeodesicErosion


class GReconstructionByErosion(Algorithm):
    def __init__(self):
        super().__init__()
        self.inputImage: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "inputImage,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        requireNoNaN(self.inputImage, self.mask)
        # The first marker must lie on the right side of the mask, as the later ones do.
        self.output = Maximum.invoke(self.inputImage, self.mask)
        # Each step keeps the pixel among its own samples, so that the steps are monotone and
        # end even for an element without its centre.
        self.output = untilStable(
            self.output,
            lambda image: Minimum.invoke(image, GGeodesicErosion.invoke(image, self.se, self.mask)),
        )

    @staticmethod
    def invoke(image: AnyImage, se: FlatSE, mask: AnyImage) -> AnyImage:
        return GReconstructionByErosion().preprocess(image, se, mask)
