"""Matching-pixels score: each region of a segmentation takes its majority reference label, and
the result is the fraction of pixels that then agree.
"""

from __future__ import annotations

import numpy as np

from ..._validate import requireLabels
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import labelFlatZones


class MP(Algorithm):
    def __init__(self):
        super().__init__()
        self.map: Image | None = None
        self.reference: Image | None = None
        self.mp: float | None = None
        self.inputFields = "map,reference"
        self.outputFields = "mp"

    def execute(self) -> None:
        if not self.map.hasSameDimensionsAs(self.reference):
            raise GlobalException("The arguments must have the same dimensions")
        requireLabels(self.reference)
        zones = labelFlatZones(self.map).reshape(-1)
        _, reference = np.unique(self.reference.getIntArray(), return_inverse=True)
        reference = reference.reshape(-1)
        votes = np.zeros((int(zones.max()) + 1, int(reference.max()) + 1), dtype=np.int64)
        np.add.at(votes, (zones, reference), 1)
        self.mp = float(votes.max(axis=1).sum()) / zones.size

    @staticmethod
    def invoke(map: Image, reference: Image) -> float:
        return MP().preprocess(map, reference)
