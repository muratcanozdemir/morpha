"""Building morpha images from NumPy arrays and reading them back."""

from __future__ import annotations

import numpy as np

from morpha import BooleanImage, ByteImage, DoubleImage


def byte_image(values: np.ndarray) -> ByteImage:
    ydim, xdim, cdim = np.atleast_3d(values).shape
    img = ByteImage(xdim, ydim, cdim)
    img.setByteArray(np.asarray(values).reshape(-1))
    return img


def double_image(values: np.ndarray) -> DoubleImage:
    ydim, xdim, cdim = np.atleast_3d(values).shape
    img = DoubleImage(xdim, ydim, cdim)
    img.setDoubleArray(np.asarray(values, dtype=np.float64).reshape(-1))
    return img


def mask_image(mask: np.ndarray) -> BooleanImage:
    img = BooleanImage(mask.shape[1], mask.shape[0], 1)
    img.setBooleanArray(np.asarray(mask, dtype=bool).reshape(-1))
    return img


def _shaped(values, img) -> np.ndarray:
    values = np.asarray(values).reshape(img.getYDim(), img.getXDim(), img.getCDim())
    return values[:, :, 0] if img.getCDim() == 1 else values


def pixels(img) -> np.ndarray:
    return _shaped(img.getByteArray(), img)


def doubles(img) -> np.ndarray:
    return _shaped(img.getDoubleArray(), img)


def bools(img) -> np.ndarray:
    return _shaped(img.getBooleanArray(), img)


def ints(img) -> np.ndarray:
    return _shaped(img.getIntArray(), img)


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two label images define the same regions."""
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1).shape[1]
    return pairs == np.unique(a).size == np.unique(b).size
