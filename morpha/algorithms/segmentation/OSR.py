"""Over-segmentation ratio: regions in the segmentation over regions in the reference."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import labelFlatZones


class OSR(Algorithm):
    def __init__(self):
        super().__init__()
        self.map: Image = UNSET
        self.reference: Image = UNSET
        self.osr: float = UNSET
        self.inputFields = "map,reference"
        self.outputFields = "osr"

    def execute(self) -> None:
        if not self.map.hasSameDimensionsAs(self.reference):
            raise GlobalException("The arguments must have the same dimensions")
        zones = int(labelFlatZones(self.map).max()) + 1
        reference = int(labelFlatZones(self.reference).max()) + 1
        self.osr = zones / reference

    @staticmethod
    def invoke(map: Image | np.ndarray, reference: Image | np.ndarray) -> float:
        return OSR().preprocess(map, reference)
