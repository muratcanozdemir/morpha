"""Principal component analysis across the channels of an image."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import requireFinite
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...Image import Image
from ..._deprecation import deprecated


class PCA(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.eigenvectors: list[list[float]] = UNSET
        self.eigenvalues: list[float] = UNSET
        self.mean: list[float] = UNSET
        self.inputFields = "input"
        self.outputFields = "output, eigenvectors, eigenvalues, mean"

    def execute(self) -> None:
        requireFinite(self.input)
        cdim, xdim, ydim = self.input.getCDim(), self.input.getXDim(), self.input.getYDim()
        if cdim == 1:
            # The single component is the channel itself, uncentred.
            self.output = self.input.newInstance(True)
            self.eigenvectors = [[1.0]]
            self.eigenvalues = [float(np.var(self.input.getDoubleArray(), ddof=xdim * ydim > 1))]
            self.mean = [0.0]
            return
        pixels = self.input.getDoubleArray().reshape(xdim * ydim, cdim)
        mean = pixels.mean(axis=0)
        centred = pixels - mean
        covariance = centred.T @ centred / max(xdim * ydim - 1, 1)
        values, vectors = np.linalg.eigh(covariance)
        order = np.argsort(values)[::-1]
        values, vectors = np.maximum(values[order], 0.0), vectors[:, order]
        # An eigenvector's sign is arbitrary: make its largest component positive.
        largest = vectors[np.abs(vectors).argmax(axis=0), np.arange(cdim)]
        vectors = vectors * np.where(largest < 0.0, -1.0, 1.0)
        self.mean = mean.tolist()
        self.eigenvalues = values.tolist()
        self.eigenvectors = vectors.tolist()
        self.output = DoubleImage(self.input, False)
        self.output.setDoubleArray((centred @ vectors).reshape(-1))

    @staticmethod
    def invoke(input: AnyImage) -> AnyImage:
        return PCA().preprocess(input)

    @staticmethod
    def invokeAll(input: AnyImage) -> list:
        return PCA().preprocessAll(input)

    @staticmethod
    @deprecated("NumPy")
    def getVariances(vals: list[float]) -> list[float]:
        """The fraction of the total variance of each eigenvalue, 0 if the total is.

        Deprecated: use NumPy.

        NumPy: ``np.divide(vals, np.sum(vals))``
        """
        total = sum(vals)
        return [v / total if total else 0.0 for v in vals]
