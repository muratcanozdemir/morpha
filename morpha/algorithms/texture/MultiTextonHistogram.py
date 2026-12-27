"""Multi-texton histogram (Liu et al., 2010).

References:

- Liu, Zhang, Hou, Li and Yang (2010), https://doi.org/10.1016/j.patcog.2010.02.012
"""

from __future__ import annotations

import math

import numpy as np

from ..._typing import UNSET
from ..._numerics import det_acos_arr
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image

CSA = 64
CSB = 18


class MultiTextonHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")

        requireByteRange(self.input)
        width = self.input.getXDim()
        height = self.input.getYDim()

        # All arrays below are held in [y, x] axis order (matching the flat-index formula ``c
        # + cdim * (x + xdim * y)``.
        full = self.input.getByteArray().reshape(height, width, self.input.getCDim())

        # Sobel gradients of each channel, the border pixels repeated outwards: padding with
        # zeros instead would put an edge around every image.
        RGB = np.pad(np.moveaxis(full.astype(np.float64), -1, 0), ((0, 0), (1, 1), (1, 1)), "edge")

        top = RGB[:, 2:, 0:-2] + 2.0 * RGB[:, 2:, 1:-1] + RGB[:, 2:, 2:]
        bottom = RGB[:, 0:-2, 0:-2] + 2.0 * RGB[:, 0:-2, 1:-1] + RGB[:, 0:-2, 2:]
        h = top - bottom  # rh, gh, bh stacked on axis 0

        right = RGB[:, 0:-2, 2:] + 2.0 * RGB[:, 1:-1, 2:] + RGB[:, 2:, 2:]
        left = RGB[:, 0:-2, 0:-2] + 2.0 * RGB[:, 1:-1, 0:-2] + RGB[:, 2:, 0:-2]
        v = right - left  # rv, gv, bv stacked on axis 0

        gxx = np.sqrt(np.sum(h * h, axis=0))
        gyy = np.sqrt(np.sum(v * v, axis=0))
        gxy = np.sum(h * v, axis=0)

        with np.errstate(invalid="ignore"):
            theta = det_acos_arr(gxy / (gxx * gyy + 0.0001)) * 180.0 / math.pi

        # 4 equal ranges per channel, and orientations in steps of 10 degrees.
        VI, SI, HI = np.moveaxis(full.astype(np.int64) // 64, -1, 0)
        ImageX = 16 * VI + 4 * SI + HI

        Ori = np.minimum(theta // (180.0 / CSB), CSB - 1).astype(np.int64)

        # A 2x2 tile is a texton if any of the four same-colour relations holds.
        nTilesX = width // 2
        nTilesY = height // 2
        Texton = np.zeros((height, width), dtype=np.int64)
        if nTilesX > 0 and nTilesY > 0:
            TL = ImageX[0 : 2 * nTilesY : 2, 0 : 2 * nTilesX : 2]
            TR = ImageX[0 : 2 * nTilesY : 2, 1 : 2 * nTilesX : 2]
            BL = ImageX[1 : 2 * nTilesY : 2, 0 : 2 * nTilesX : 2]
            BR = ImageX[1 : 2 * nTilesY : 2, 1 : 2 * nTilesX : 2]

            anyMatch = (TL == BR) | (BL == TR) | (TL == TR) | (TL == BL)
            maskBlock = np.repeat(np.repeat(anyMatch, 2, axis=0), 2, axis=1)
            region = ImageX[0 : 2 * nTilesY, 0 : 2 * nTilesX]
            Texton[0 : 2 * nTilesY, 0 : 2 * nTilesX] = np.where(maskBlock, region, 0)

        n_bins = CSA + CSB
        D = 1

        def scatter(orimatch_idx: np.ndarray, textonmatch_idx: np.ndarray) -> np.ndarray:
            counts = np.bincount(orimatch_idx.ravel(), minlength=n_bins)
            counts = counts + np.bincount(CSA + textonmatch_idx.ravel(), minlength=n_bins)
            return counts[:n_bins]

        # Horizontal (y + D)
        condH1 = Ori[D:, :] == Ori[:-D, :]
        condH2 = Texton[D:, :] == Texton[:-D, :]
        MatrixH = scatter(Texton[:-D, :][condH1], Ori[:-D, :][condH2])

        # Vertical (x + D)
        condV1 = Ori[:, D:] == Ori[:, :-D]
        condV2 = Texton[:, D:] == Texton[:, :-D]
        MatrixV = scatter(Texton[:, :-D][condV1], Ori[:, :-D][condV2])

        # Right diagonal (x + D, y + D)
        condRD1 = Ori[D:, D:] == Ori[:-D, :-D]
        condRD2 = Texton[D:, D:] == Texton[:-D, :-D]
        MatrixRD = scatter(Texton[:-D, :-D][condRD1], Ori[:-D, :-D][condRD2])

        # Left diagonal (x - D, y + D)
        A_ori = Ori[D:, 0 : width - D]
        B_ori = Ori[0 : height - D, D:width]
        A_tex = Texton[D:, 0 : width - D]
        B_tex = Texton[0 : height - D, D:width]
        condLD1 = A_ori == B_ori
        condLD2 = A_tex == B_tex
        MatrixLD = scatter(B_tex[condLD1], B_ori[condLD2])

        self.output = [0.0] * n_bins
        for i in range(n_bins):
            self.output[i] = (
                int(MatrixH[i]) + int(MatrixV[i]) + int(MatrixRD[i]) + int(MatrixLD[i])
            ) / 4.0

    @staticmethod
    def invoke(image: Image | np.ndarray) -> list[float]:
        return MultiTextonHistogram().preprocess(image)
