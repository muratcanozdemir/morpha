from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FlatSE
from ....arithmetic.Equal import Equal
from .BGeodesicDilation import BGeodesicDilation


class BReconstructionByDilation(Algorithm):
    def __init__(self):
        super().__init__()
        self.marker: Image | None = None
        self.mask: Image | None = None
        self.se: FlatSE | None = None
        self.output: Image | None = None
        self.inputFields = "marker,se,mask"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.marker
        while True:
            tmp = self.output
            self.output = BGeodesicDilation.invoke(tmp, self.se, self.mask)
            if Equal.invoke(tmp, self.output):
                break

    @staticmethod
    def invoke(marker: Image, se: FlatSE, mask: Image) -> Image:
        return BReconstructionByDilation().preprocess(marker, se, mask)
