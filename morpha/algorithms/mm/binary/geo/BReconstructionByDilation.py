"""Binary reconstruction by dilation: repeats the geodesic dilation by ``se`` under the mask until
nothing changes.
"""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Equal import Equal
from ....arithmetic.Minimum import Minimum
from .BGeodesicDilation import BGeodesicDilation


class BReconstructionByDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.marker: Image = UNSET
        self.mask: Image = UNSET
        self.se: FlatSE = UNSET
        self.output: Image = UNSET
        self.inputFields = "marker,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        # The first marker must lie on the right side of the mask, as the later ones do.
        marker = self.marker.newInstance(False)
        marker.setBooleanArray(self.marker.getBooleanArray())
        mask = self.mask.newInstance(False)
        mask.setBooleanArray(self.mask.getBooleanArray())
        self.output = Minimum.invoke(marker, mask)
        while True:
            tmp = self.output
            self.output = BGeodesicDilation.invoke(tmp, self.se, self.mask)
            if Equal.invoke(tmp, self.output):
                break

    @staticmethod
    def invoke(marker: AnyImage, se: FlatSE, mask: AnyImage) -> AnyImage:
        return BReconstructionByDilation().preprocess(marker, se, mask)
