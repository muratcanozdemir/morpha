"""Angles between the stalk, tip, leftmost and rightmost points of a leaf, plus its aspect."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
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
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only single-channel images are supported")

        if not self.input.getBooleanArray().any():
            raise GlobalException("Empty shape: the image has no foreground")

        inputPR = PetioleRemoval.invoke(self.input)
        petiole = Minimum.invoke(self.input, Inversion.invoke(inputPR))

        leaf = inputPR.getBooleanArray().reshape(inputPR.getYDim(), inputPR.getXDim())
        if not leaf.any():
            raise GlobalException("Angles are undefined: nothing is left without the stalk")
        ys, xs = np.nonzero(leaf)  # in row order

        # The stalk's topmost pixel, or the middle of the bottom edge where there is no stalk.
        if petiole.getBooleanArray().any():
            mask = petiole.getBooleanArray().reshape(petiole.getYDim(), petiole.getXDim())
            stalkYs, stalkXs = np.nonzero(mask)
            stalk = Point(stalkXs[0], stalkYs[0])
        else:
            stalk = Point(self.input.getXDim() // 2, self.input.getYDim() - 1)

        # Of several extreme pixels, the tip is the leftmost and the sides are the topmost.
        tip = Point(xs[0], ys[0])
        left = Point(xs.min(), ys[np.argmin(xs)])
        right = Point(xs.max(), ys[np.argmax(xs)])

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

        self.output[0] = float(abs(Tools.getAngleABC(left, tip, right)))
        self.output[1] = float(abs(Tools.getAngleABC(stalk, left, tip)))
        self.output[2] = float(abs(Tools.getAngleABC(right, stalk, left)))
        self.output[3] = float(abs(Tools.getAngleABC(tip, right, stalk)))
        self.output[4] = fdiv(float(stalk.y - tip.y), float(right.x - left.x))

    @staticmethod
    def invoke(img: Image | np.ndarray) -> list[float]:
        return Angles().preprocess(img)
