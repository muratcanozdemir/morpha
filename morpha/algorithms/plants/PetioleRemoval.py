"""Remove the leaf stalk, found by a top-hat with a horizontal line."""

from __future__ import annotations

from ...Algorithm import Algorithm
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
        self.output: Image | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Sorry, only mono-channel images for now...")

        self.output = self.input.newInstance(True)

        self.input = BTopHat.invoke(self.input, FlatSE.hLine(31))

        CCs = ConnectedComponents.invoke(self.input)

        maxDims = [0] * len(CCs)
        i = 0
        for CC in CCs:
            leftX = 2147483647
            rightX = 0

            topY = 2147483647
            bottomY = 0
            for p in CC:
                if p.x < leftX:
                    leftX = p.x
                if p.x > rightX:
                    rightX = p.x
                if p.y > bottomY:
                    bottomY = p.y
                if p.y < topY:
                    topY = p.y

            maxDims[i] = max(rightX - leftX, bottomY - topY)
            i += 1

        max1 = 0
        index1 = 0
        for j in range(len(maxDims)):
            if maxDims[j] > max1:
                max1 = maxDims[j]
                index1 = j

        max2 = 0
        index2 = 0
        for j in range(len(maxDims)):
            if j != index1:
                if maxDims[j] > max2:
                    max2 = maxDims[j]
                    index2 = j

        if max1 < 20 or (
            Tools.centroid(CCs[index1]).y < 400 and Tools.centroid(CCs[index2]).y < 400
        ):
            return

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
    def invoke(img: Image) -> Image:
        return PetioleRemoval().preprocess(img)
