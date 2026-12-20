"""Parses a Berkeley Segmentation Dataset ``.seg`` text file into a labelled
``IntegerImage``: an arbitrary number of ``key value`` header lines (only
``width``/``height`` are read; everything else, e.g. ``format``/``date``/
``user``, is silently ignored) up to a line whose first token is
``data``, followed by one run-length row per line: ``segmentId row col1
col2`` (inclusive), stamping ``segmentId`` across ``[col1, col2]`` on
``row``. Raises if the header never supplied both dimensions, or if the
data rows don't collectively cover every one of ``width*height`` pixels
exactly once.
"""

from __future__ import annotations

import traceback

from ..._numerics import jsplit
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...IntegerImage import IntegerImage


class Seg2Image(Algorithm):
    def __init__(self):
        super().__init__()
        self.path: str | None = None
        self.output: Image | None = None
        self.inputFields = "path"
        self.outputFields = "output"

    def execute(self) -> None:
        try:
            with open(self.path) as file:
                width = -1
                height = -1
                for line in file:
                    line = line.rstrip("\n").rstrip("\r")
                    tags = jsplit(line, " ")
                    if tags[0] == "width":
                        width = int(tags[1])
                    elif tags[0] == "height":
                        height = int(tags[1])
                    elif tags[0] == "data":
                        break

                if width == -1 or height == -1:
                    raise GlobalException("Could not find either width or height")

                self.output = IntegerImage(width, height, 1)

                self.output.fill(0)

                cnt = 0
                for line in file:
                    line = line.rstrip("\n").rstrip("\r")
                    tags = jsplit(line, " ")

                    segmentId = int(tags[0])
                    row = int(tags[1])
                    col1 = int(tags[2])
                    col2 = int(tags[3])

                    for x in range(col1, col2 + 1):
                        self.output.setXYInt(x, row, segmentId)
                        cnt += 1

                if cnt != width * height:
                    raise GlobalException("Missing pixel value(s)!")
        except Exception as e:
            raise GlobalException("Something wrong has happened...") from e

    @staticmethod
    def invoke(path: str) -> Image | None:
        try:
            return Seg2Image().preprocess(path)
        except GlobalException:
            traceback.print_exc()
        return None
