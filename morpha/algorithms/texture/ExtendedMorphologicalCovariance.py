"""Extended morphological covariance (ECOV): for each pixel, the radius at which circles, or
the triplets of a centre and two opposite points of a circle, respond most; the values are the
fractions of pixels per radius. With ``n = size`` the output holds, in order:

- ``2n``: circle histograms of erosion and dilation;
- ``4n``: of opening, largest then second largest change, and the same for closing;
- ``2(n + 1)``: of the number of radii whose opening, then closing, changes a pixel;
- ``10n``: triplet openings and closings reduced over the orientations by maximum (closings
  by minimum), minimum, median, variance and the angle between the largest and smallest
  response, a pair of histograms each.

For ``n = 12`` these are the 218 values of Aptoula's table 1, in another order.

References:

- Aptoula (2012), https://doi.org/10.1016/j.patcog.2012.06.004
- Korkmaz and Aptoula (2012), https://doi.org/10.1109/SIU.2012.6204455
"""

from __future__ import annotations

import math

import numpy as np

from ..._typing import UNSET
from ..._validate import requireAtLeast
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ..arithmetic.Maximum import Maximum
from ..arithmetic.Minimum import Minimum
from ..mm.gray.GClosing import GClosing
from ..mm.gray.GDilation import GDilation
from ..mm.gray.GErosion import GErosion
from ..mm.gray.GOpening import GOpening


def _runningExtreme(stack: np.ndarray, init: float, greater: bool) -> np.ndarray:
    """Index along the first axis of the first strict maximum (or minimum) of ``stack`` that
    beats ``init``, and 0 where none does.
    """
    n = stack.shape[0]
    best = np.full(stack.shape[1:], init, dtype=np.float64)
    idx = np.zeros(stack.shape[1:], dtype=np.int64)
    for k in range(n):
        d = stack[k]
        cond = d > best if greater else d < best
        idx = np.where(cond, k, idx)
        best = np.where(cond, d, best)
    return idx


def _angleBetweenExtremes(stack: np.ndarray) -> np.ndarray:
    """The angle between the orientations of the largest and smallest responses, at most a
    right angle so that it does not change when the profile is rotated.
    """
    n = stack.shape[0]
    apart = np.abs(_runningExtreme(stack, 0.0, True) - _runningExtreme(stack, math.inf, False))
    # The fraction first: equal angles of different radii are then equal numbers.
    return np.minimum(apart, n - apart) / n * math.pi


class ExtendedMorphologicalCovariance(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.size: int = UNSET
        self._imageSize: int = 0
        self.inputFields = "input, size"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        requireAtLeast("size", self.size, 1)
        size = self.size
        self.output = [0.0] * (
            2 * size * 2
            + size * 2
            + (size + 1) * 2
            + 2 * size
            + 2 * size
            + 2 * size
            + 2 * size
            + 2 * size
        )

        self._imageSize = self.input.getSize()

        tmpsO: list[Image] = [UNSET] * size
        tmpsC: list[Image] = [UNSET] * size

        ses: list[FlatSE] = [UNSET] * size
        for i in range(1, size + 1):
            ses[i - 1] = FlatSE.circle(i)

            tmpsO[i - 1] = GErosion.invoke(self.input, ses[i - 1])
            tmpsC[i - 1] = GDilation.invoke(self.input, ses[i - 1])

        offset = 0

        self._histoED(tmpsO, tmpsC, ses, offset)
        for i in range(1, size + 1):
            tmpsO[i - 1] = GDilation.invoke(tmpsO[i - 1], ses[i - 1])
            tmpsC[i - 1] = GErosion.invoke(tmpsC[i - 1], ses[i - 1])
        offset += size * 2

        self._histoOCDouble(tmpsO, tmpsC, ses, offset)

        offset += 4 * size

        self._locHistoOC(tmpsO, tmpsC, offset)

        offset += 2 * (size + 1)

        tmpsO2: list[list[Image]] = [[] for _ in range(size)]
        tmpsC2: list[list[Image]] = [[] for _ in range(size)]
        for i in range(1, size + 1):
            sesPc = FlatSE.pointCouples(i)
            tmpsO2[i - 1] = []
            tmpsC2[i - 1] = []
            for k in range(len(sesPc)):
                tmpsO2[i - 1].append(GOpening.invoke(self.input, sesPc[k]))
                tmpsC2[i - 1].append(GClosing.invoke(self.input, sesPc[k]))

        self._ritMaxMin(tmpsO2, tmpsC2, offset)
        offset += size * 2

        self._ritMinMin(tmpsO2, tmpsC2, offset)
        offset += size * 2

        self._ritMedMed(tmpsO2, tmpsC2, offset)
        offset += size * 2

        self._ritVarVar(tmpsO2, tmpsC2, offset)
        offset += size * 2

        self._ritAngleDiffAngleDiff(tmpsO2, tmpsC2, offset)
        for i in range(len(self.output)):
            self.output[i] = fdiv(self.output[i], self._imageSize)

    def _ritAngleDiffAngleDiff(
        self, tmpsO2: list[list[Image]], tmpsC2: list[list[Image]], offset: int
    ) -> None:
        size = self.size
        tmpsO: list[np.ndarray] = [UNSET] * size
        tmpsC: list[np.ndarray] = [UNSET] * size
        for j in range(size):
            n = len(tmpsO2[j])

            stackO = np.stack([tmpsO2[j][k].getDoubleArray() for k in range(n)])
            tmpsO[j] = _angleBetweenExtremes(stackO)

            stackC = np.stack([tmpsC2[j][k].getDoubleArray() for k in range(n)])
            tmpsC[j] = _angleBetweenExtremes(stackC)

        dO_stack = np.stack(tmpsO)
        dC_stack = np.stack(tmpsC)
        idxO = _runningExtreme(dO_stack, 0.0, True)
        idxC = _runningExtreme(dC_stack, 0.0, True)

        countsO = np.bincount(idxO, minlength=size)
        countsC = np.bincount(idxC, minlength=size)
        for k in range(size):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + k] += float(countsC[k])

    def _ritVarVar(self, tmpsO2: list[list[Image]], tmpsC2: list[list[Image]], offset: int) -> None:
        size = self.size
        tmpsO: list[Image] = [UNSET] * size
        tmpsC: list[Image] = [UNSET] * size
        for j in range(size):
            tmpsO[j] = DoubleImage(self.input, False)
            tmpsC[j] = DoubleImage(self.input, False)

            n = len(tmpsO2[j])
            for i in range(self._imageSize):
                mean = 0.0
                var = 0.0
                for k in range(n):
                    mean += tmpsO2[j][k].getDouble(i)
                mean = fdiv(mean, n)
                for k in range(n):
                    var += (mean - tmpsO2[j][k].getDouble(i)) * (mean - tmpsO2[j][k].getDouble(i))
                var = fdiv(var, n)

                tmpsO[j].setDouble(i, var)

                mean = 0.0
                var = 0.0
                for k in range(n):
                    mean += tmpsC2[j][k].getDouble(i)
                mean = fdiv(mean, n)
                for k in range(n):
                    var += (mean - tmpsC2[j][k].getDouble(i)) * (mean - tmpsC2[j][k].getDouble(i))
                var = fdiv(var, n)

                tmpsC[j].setDouble(i, var)

        for i in range(self._imageSize):
            indexO = 0
            maxO = 0.0

            indexC = 0
            maxC = 0.0
            for j in range(size):
                dO = tmpsO[j].getDouble(i)
                dC = tmpsC[j].getDouble(i)

                tmp = dO
                if tmp > maxO:
                    maxO = tmp
                    indexO = j

                tmp = dC
                if tmp > maxC:
                    maxC = tmp
                    indexC = j

            self.output[offset + indexO] += 1.0
            self.output[offset + size + indexC] += 1.0

    def _ritMedMed(self, tmpsO2: list[list[Image]], tmpsC2: list[list[Image]], offset: int) -> None:
        size = self.size
        tmpsO: list[np.ndarray] = [UNSET] * size
        tmpsC: list[np.ndarray] = [UNSET] * size
        for j in range(size):
            n = len(tmpsO2[j])

            stackO = np.stack([tmpsO2[j][k].getDoubleArray() for k in range(n)])
            stackO.sort(axis=0)
            tmpsO[j] = stackO[n // 2]

            stackC = np.stack([tmpsC2[j][k].getDoubleArray() for k in range(n)])
            stackC.sort(axis=0)
            tmpsC[j] = stackC[n // 2]

        dO_stack = np.stack(tmpsO)
        dC_stack = np.stack(tmpsC)
        idxO = _runningExtreme(dO_stack, 0.0, True)
        idxC = _runningExtreme(dC_stack, 0.0, True)

        countsO = np.bincount(idxO, minlength=size)
        countsC = np.bincount(idxC, minlength=size)
        for k in range(size):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + k] += float(countsC[k])

    def _ritMinMin(self, tmpsO2: list[list[Image]], tmpsC2: list[list[Image]], offset: int) -> None:
        """Histograms of the winning scale after reducing both families over orientations by minimum."""
        size = self.size
        tmpsO: list[Image] = [UNSET] * size
        tmpsC: list[Image] = [UNSET] * size
        for i in range(size):
            n = len(tmpsO2[i])
            tmpsO[i] = tmpsO2[i][0]
            for j in range(1, n):
                tmpsO[i] = Minimum.invoke(tmpsO[i], tmpsO2[i][j])

            tmpsC[i] = tmpsC2[i][0]
            for j in range(1, n):
                tmpsC[i] = Minimum.invoke(tmpsC[i], tmpsC2[i][j])

        dO_stack = np.stack([tmpsO[j].getDoubleArray() for j in range(size)])
        dC_stack = np.stack([tmpsC[j].getDoubleArray() for j in range(size)])
        idxO = _runningExtreme(dO_stack, 0.0, True)
        idxC = _runningExtreme(dC_stack, 0.0, True)

        countsO = np.bincount(idxO, minlength=size)
        countsC = np.bincount(idxC, minlength=size)
        for k in range(size):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + k] += float(countsC[k])

    def _ritMaxMin(self, tmpsO2: list[list[Image]], tmpsC2: list[list[Image]], offset: int) -> None:
        """As ``_ritMinMin``, with the opening family reduced by maximum."""
        size = self.size
        tmpsO: list[Image] = [UNSET] * size
        tmpsC: list[Image] = [UNSET] * size
        for i in range(size):
            n = len(tmpsO2[i])
            tmpsO[i] = tmpsO2[i][0]
            for j in range(1, n):
                tmpsO[i] = Maximum.invoke(tmpsO[i], tmpsO2[i][j])

            tmpsC[i] = tmpsC2[i][0]
            for j in range(1, n):
                tmpsC[i] = Minimum.invoke(tmpsC[i], tmpsC2[i][j])

        dO_stack = np.stack([tmpsO[j].getDoubleArray() for j in range(size)])
        dC_stack = np.stack([tmpsC[j].getDoubleArray() for j in range(size)])
        idxO = _runningExtreme(dO_stack, 0.0, True)
        idxC = _runningExtreme(dC_stack, 0.0, True)

        countsO = np.bincount(idxO, minlength=size)
        countsC = np.bincount(idxC, minlength=size)
        for k in range(size):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + k] += float(countsC[k])

    def _locHistoOC(self, tmpsO: list[Image], tmpsC: list[Image], offset: int) -> None:
        size = self.size
        original = self.input.getDoubleArray()

        countO = np.zeros(original.shape, dtype=np.int64)
        countC = np.zeros(original.shape, dtype=np.int64)
        for i in range(size):
            diffO = tmpsO[i].getDoubleArray() - original
            mismatchO = ~((diffO >= -1.0e-8) & (diffO <= 1.0e-8))
            countO += mismatchO

            diffC = tmpsC[i].getDoubleArray() - original
            mismatchC = ~((diffC >= -1.0e-8) & (diffC <= 1.0e-8))
            countC += mismatchC

        countsO = np.bincount(countO, minlength=size + 1)
        countsC = np.bincount(countC, minlength=size + 1)
        for k in range(size + 1):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + 1 + k] += float(countsC[k])

    def _histoED(
        self, tmpsO: list[Image], tmpsC: list[Image], ses: list[FlatSE], offset: int
    ) -> None:
        size = self.size
        original = self.input.getDoubleArray()
        divisors = np.array(
            [len(ses[j].getCoords()) for j in range(size)], dtype=np.float64
        ).reshape(size, 1)

        dO_stack = np.stack([tmpsO[j].getDoubleArray() for j in range(size)])
        dC_stack = np.stack([tmpsC[j].getDoubleArray() for j in range(size)])

        tmpO_stack = (original[None, :] - dO_stack) / divisors
        tmpC_stack = (dC_stack - original[None, :]) / divisors

        idxO = _runningExtreme(tmpO_stack, 0.0, True)
        idxC = _runningExtreme(tmpC_stack, 0.0, True)

        countsO = np.bincount(idxO, minlength=size)
        countsC = np.bincount(idxC, minlength=size)
        for k in range(size):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + k] += float(countsC[k])

    def _histoOCDouble(
        self, tmpsO: list[Image], tmpsC: list[Image], ses: list[FlatSE], offset: int
    ) -> None:
        """Histograms of the winning scale by absolute difference from the input per SE pixel."""
        size = self.size
        original = self.input.getDoubleArray()
        n = original.shape[0]
        divisors = np.array(
            [len(ses[j].getCoords()) for j in range(size)], dtype=np.float64
        ).reshape(size, 1)

        dO_stack = np.stack([tmpsO[j].getDoubleArray() for j in range(size)])
        dC_stack = np.stack([tmpsC[j].getDoubleArray() for j in range(size)])

        absO = np.abs(original[None, :] - dO_stack) / divisors
        absC = np.abs(dC_stack - original[None, :]) / divisors

        idxO = _runningExtreme(absO, 0.0, True)
        idxC = _runningExtreme(absC, 0.0, True)

        pix = np.arange(n)
        absO2 = absO.copy()
        absO2[idxO, pix] = -1.0
        absC2 = absC.copy()
        absC2[idxC, pix] = -1.0

        idxO2 = _runningExtreme(absO2, -0.5, True)  # not the radius taken above
        idxC2 = _runningExtreme(absC2, -0.5, True)

        countsO = np.bincount(idxO, minlength=size)
        countsO2 = np.bincount(idxO2, minlength=size)
        countsC = np.bincount(idxC, minlength=size)
        countsC2 = np.bincount(idxC2, minlength=size)
        for k in range(size):
            self.output[offset + k] += float(countsO[k])
            self.output[offset + size + k] += float(countsO2[k])
            self.output[offset + 2 * size + k] += float(countsC[k])
            self.output[offset + 3 * size + k] += float(countsC2[k])

    @staticmethod
    def invoke(image: Image | np.ndarray, size: int) -> list[float]:
        return ExtendedMorphologicalCovariance().preprocess(image, size)
