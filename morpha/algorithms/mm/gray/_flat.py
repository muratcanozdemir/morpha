"""Neighbourhood extrema shared by the grey-level operators."""

from __future__ import annotations

import numpy as np


def shifted_extremum(image: np.ndarray, terms, pick: np.ufunc) -> np.ndarray:
    """``pick`` (``np.fmax`` or ``np.fmin``) over ``image[y - py, x - px] + weight``.

    ``image`` is ``(ydim, xdim, cdim)`` and ``terms`` yields ``(px, py, weight)``. Samples
    outside the image are ignored; a pixel with no sample at all keeps its value.
    """
    ydim, xdim = image.shape[:2]
    result = np.full(image.shape, -np.inf if pick is np.fmax else np.inf)
    touched = np.zeros((ydim, xdim), dtype=bool)
    for px, py, weight in terms:
        dy0, dy1 = max(0, py), min(ydim, ydim + py)
        dx0, dx1 = max(0, px), min(xdim, xdim + px)
        if dy1 <= dy0 or dx1 <= dx0:
            continue
        window = result[dy0:dy1, dx0:dx1]
        pick(window, image[dy0 - py : dy1 - py, dx0 - px : dx1 - px] + weight, out=window)
        touched[dy0:dy1, dx0:dx1] = True
    return np.where(touched[:, :, None], result, image)


def nonflat_dilation(image: np.ndarray, se) -> np.ndarray:
    """``max(image[x - b] + se[b])``, unquantised."""
    terms = (
        (p.x, p.y, se.getXYDouble(p.x + se.center.x, p.y + se.center.y)) for p in se.getCoords()
    )
    return shifted_extremum(image, terms, np.fmax)


def nonflat_erosion(image: np.ndarray, se) -> np.ndarray:
    """``min(image[x + b] - se[b])``, unquantised."""
    se = se.reflection()
    terms = (
        (p.x, p.y, -se.getXYDouble(p.x + se.center.x, p.y + se.center.y)) for p in se.getCoords()
    )
    return shifted_extremum(image, terms, np.fmin)
