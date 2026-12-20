"""Erosion for covariances, where what lies outside the image is background."""

from __future__ import annotations

import numpy as np

from ...Image import Image


def erodeOnBackground(erosion, image: Image, se, reach: int) -> Image:
    """``erosion`` of ``image`` by ``se``, whose offsets are at most ``reach`` from the centre.

    A covariance pairs points that need not include the centre, so ignoring the samples outside
    the image, as erosion otherwise does, would let a border pixel pass on one point of the pair
    and give a ratio above 1.
    """
    xdim, ydim, cdim = image.getXDim(), image.getYDim(), image.getCDim()
    pixels = image.getDoubleArray().reshape(ydim, xdim, cdim)
    padded = image.newInstance(xdim + 2 * reach, ydim + 2 * reach, cdim)
    padded.setDoubleArray(np.pad(pixels, ((reach, reach), (reach, reach), (0, 0))).reshape(-1))
    eroded = erosion.invoke(padded, se)
    inner = eroded.getDoubleArray().reshape(ydim + 2 * reach, xdim + 2 * reach, cdim)
    output = image.newInstance(False)
    output.setDoubleArray(inner[reach : reach + ydim, reach : reach + xdim].reshape(-1))
    return output
