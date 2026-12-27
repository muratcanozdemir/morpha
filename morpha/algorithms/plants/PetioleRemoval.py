"""Remove the leaf stalk, found by a top-hat with a horizontal line."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ...util.Tools import Tools
from ..geometric.KeepLargestCC import KeepLargestCC
from ..mm.binary.BTopHat import BTopHat
from ..shape.ConnectedComponents import ConnectedComponents


class PetioleRemoval(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only single-channel images are supported")

        self.output = BooleanImage(self.input, True)
        shape = self.input.getBooleanArray().reshape(self.input.getYDim(), self.input.getXDim())

        self.input = BTopHat.invoke(self.input, FlatSE.hLine(31))

        CCs = ConnectedComponents.invoke(self.input)
        # The longer side of each residue of the top-hat.
        lengths = [
            max(
                max(p.x for p in CC) - min(p.x for p in CC),
                max(p.y for p in CC) - min(p.y for p in CC),
            )
            for CC in CCs
        ]
        order = sorted(range(len(CCs)), key=lambda i: -lengths[i])
        if not order or lengths[order[0]] < 20:
            return

        # A stalk hangs low: one of the two longest residues must be centred below the
        # middle of the shape.
        rows = np.nonzero(shape.any(axis=1))[0]
        middle = (rows[0] + rows[-1]) / 2
        if all(Tools.centroid(CCs[i]).y < middle for i in order[:2]):
            return

        index1 = order[0]
        index2 = order[1] if len(order) > 1 else order[0]
        max1, max2 = lengths[index1], lengths[index2] if len(order) > 1 else 0

        indexMax = index1
        if max2 > 0 and max1 / max2 < 3.0:
            centroid1 = Tools.centroid(CCs[index1])
            centroid2 = Tools.centroid(CCs[index2])
            if centroid2.y > centroid1.y:
                indexMax = index2

        for p in CCs[indexMax]:
            self.output.setXYBoolean(p.x, p.y, False)

        self.output = KeepLargestCC.invoke(self.output)

    @staticmethod
    def invoke(img: AnyImage) -> AnyImage:
        return PetioleRemoval().preprocess(img)
