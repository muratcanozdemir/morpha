"""Angles between the stalk, tip, leftmost and rightmost points of a leaf, plus its aspect."""

from __future__ import annotations

import numpy as np

from ..._numerics import Point, fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ..arithmetic.Minimum import Minimum
from ..point.Inversion import Inversion
from .PetioleRemoval import PetioleRemoval


class Angles(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Sorry, only mono-channel images for now...")

        if not self.input.getBooleanArray().any():
            raise GlobalException("Empty shape: the image has no foreground")

        inputPR = PetioleRemoval.invoke(self.input)
        petiole = Minimum.invoke(self.input, Inversion.invoke(inputPR))

        stalk = Point(0, 0)
        tip = Point(0, 0)
        left = Point(0, 0)
        right = Point(0, 0)

        # All four loops are `for x: for y:` (x-outer, y-inner) with a *strict* `<`/`>`
        # update, which collapses to:
        #   - "y < best.y" (stalk, tip): only a column whose own topmost
        #     True pixel beats the running global-min y can ever update, so
        #     the final point is (smallest x among the columns achieving the
        #     global-min y) -- i.e. min-y-then-min-x.
        #   - "x < best.x" (left): best.x only ever shrinks, and x increases
        #     monotonically through the scan, so once any column sets it,
        #     every later (larger-x) column fails the check forever -- only
        #     the *first* column (in x order) with a True pixel ever wins,
        #     at its own topmost True row -- i.e. min-x-then-min-y.
        #   - "x > best.x" (right): symmetric to `left`, but best.x only
        #     ever grows, so *every* column with a True pixel re-wins over
        #     the previous one -- the *last* (largest-x) column with a True
        #     pixel is the final winner, again at its own topmost True row
        #     -- i.e. max-x-then-min-y.
        # Masks are (ydim, xdim) to match the [y][x] storage layout;
        # np.argmax on a boolean array returns the *first* True index,
        # which is exactly the tie-break each case above needs.
        if not petiole.isEmpty(0):
            stalk.x, stalk.y = 0, 600
            petioleMask = petiole.getBooleanArray().reshape(petiole.getYDim(), petiole.getXDim())
            if petioleMask.any():
                rowsWithTrue = np.any(petioleMask, axis=1)
                yStar = int(np.argmax(rowsWithTrue))
                xStar = int(np.argmax(petioleMask[yStar]))
                stalk.x, stalk.y = xStar, yStar
        else:
            stalk.x = self.input.getXDim() // 2
            stalk.y = self.input.getYDim() - 1

        tip.x = 0
        tip.y = 600

        left.x = 1000
        left.y = 0

        right.x = 0
        right.y = 0

        prMask = inputPR.getBooleanArray().reshape(inputPR.getYDim(), inputPR.getXDim())
        if prMask.any():
            rowsWithTrue = np.any(prMask, axis=1)
            tipY = int(np.argmax(rowsWithTrue))
            tipX = int(np.argmax(prMask[tipY]))
            tip.x, tip.y = tipX, tipY

            colsWithTrue = np.any(prMask, axis=0)
            leftX = int(np.argmax(colsWithTrue))
            leftY = int(np.argmax(prMask[:, leftX]))
            left.x, left.y = leftX, leftY

            rightX = len(colsWithTrue) - 1 - int(np.argmax(colsWithTrue[::-1]))
            if rightX > 0:
                rightY = int(np.argmax(prMask[:, rightX]))
                right.x, right.y = rightX, rightY

        # An angle needs its vertex apart from the two points it joins.
        triples = [
            (left, tip, right),
            (stalk, left, tip),
            (right, stalk, left),
            (tip, right, stalk),
        ]
        if any((b.x, b.y) in ((a.x, a.y), (c.x, c.y)) for a, b, c in triples):
            raise GlobalException("Angles are undefined: two of the leaf's landmarks coincide")

        self.output = [0.0] * 5

        self.output[0] = abs(Tools.getAngleABC(left, tip, right))
        self.output[1] = abs(Tools.getAngleABC(stalk, left, tip))
        self.output[2] = abs(Tools.getAngleABC(right, stalk, left))
        self.output[3] = abs(Tools.getAngleABC(tip, right, stalk))
        self.output[4] = fdiv(float(stalk.y - tip.y), float(right.x - left.x))

    @staticmethod
    def invoke(img: Image) -> list[float]:
        return Angles().preprocess(img)
