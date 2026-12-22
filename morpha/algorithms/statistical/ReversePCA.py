"""Reconstruct an image from its principal components, eigenvectors and mean."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class ReversePCA(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.eigenvectors: list[list[float]] = UNSET
        self.mean: list[float] = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,eigenvectors,mean"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim, xdim, ydim = self.input.getCDim(), self.input.getXDim(), self.input.getYDim()
        scores = self.input.getDoubleArray().reshape(xdim * ydim, cdim)
        vectors = np.asarray(self.eigenvectors)
        if vectors.ndim != 2 or vectors.shape[0] != cdim or len(self.mean) != cdim:
            raise GlobalException("The eigenvectors and mean must match the image's channels")
        pixels = np.asarray(self.mean) + sum(
            scores[:, k, None] * vectors[:, k] for k in range(vectors.shape[1])
        )
        self.output = self.input.newInstance(False)
        self.output.setDoubleArray(pixels.reshape(-1))

    @staticmethod
    def invoke(input: AnyImage, eigenvectors: list[list[float]], mean: list[float]) -> AnyImage:
        return ReversePCA().preprocess(input, eigenvectors, mean)
