"""Over-segmentation ratio: regions in the segmentation over regions in the reference."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...Image import Image
from ._util import labelFlatZones


class OSR(Algorithm):
    def __init__(self):
        super().__init__()
        self.map: Image | None = None
        self.reference: Image | None = None
        self.osr: float | None = None
        self.inputFields = "map,reference"
        self.outputFields = "osr"

    def execute(self) -> None:
        zones = int(labelFlatZones(self.map).max()) + 1
        reference = int(labelFlatZones(self.reference).max()) + 1
        self.osr = zones / reference

    @staticmethod
    def invoke(map: Image, reference: Image) -> float:
        return OSR().preprocess(map, reference)
