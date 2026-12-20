"""Contour tracing, bounding boxes and band splitting."""

from __future__ import annotations

import math

import numpy as np

from ..._validate import requireAtLeast
from ...Image import Image
from ..geometric.ImageCentroid import ImageCentroid


def booleanBBox(img: Image) -> tuple[int, int, int, int]:
    xdim = img.getXDim()
    ydim = img.getYDim()
    mask = img.getBooleanArray().reshape(ydim, xdim)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return ydim, 0, xdim, 0
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


# Clockwise in image coordinates (y grows downwards), starting west.
_MOORE = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]


def traceContours(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Outer boundary of each 8-connected component of a ``[y][x]`` mask, as ``(x, y)``
    points in clockwise order (Moore-neighbour tracing)."""
    ydim, xdim = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    contours = []

    def inside(x, y):
        return 0 <= x < xdim and 0 <= y < ydim and bool(mask[y, x])

    for y0, x0 in zip(*np.nonzero(mask)):
        start = (int(x0), int(y0))
        if seen[y0, x0]:
            continue
        stack = [start]
        seen[y0, x0] = True
        while stack:
            x, y = stack.pop()
            for dx, dy in _MOORE:
                if inside(x + dx, y + dy) and not seen[y + dy, x + dx]:
                    seen[y + dy, x + dx] = True
                    stack.append((x + dx, y + dy))
        # The first pixel in scan order has nothing to its west: start looking there.
        contour = [start]
        point, back = start, 0
        first_move = None
        while True:
            for turn in range(1, 9):
                d = (back + turn) % 8
                nxt = (point[0] + _MOORE[d][0], point[1] + _MOORE[d][1])
                if inside(*nxt):
                    break
            else:
                break  # isolated pixel
            if point == start:
                if first_move == nxt:
                    break
                if first_move is None:
                    first_move = nxt
            # Resume from the last background neighbour examined before the move.
            previous = (d - 1) % 8
            last = (point[0] + _MOORE[previous][0], point[1] + _MOORE[previous][1])
            back = _MOORE.index((last[0] - nxt[0], last[1] - nxt[1]))
            point = nxt
            contour.append(point)
        if len(contour) > 1 and contour[-1] == start:
            contour.pop()
        contours.append(contour)
    return contours


def boundary(img: Image) -> list[tuple[int, int]]:
    """All outer boundaries of a mono-channel image, one component after another."""
    mask = img.getBooleanArray().reshape(img.getYDim(), img.getXDim())
    return [point for contour in traceContours(mask) for point in contour]


def centroidDistances(img: Image, points: list[tuple[int, int]]) -> np.ndarray:
    centroid = ImageCentroid.invoke(img)
    return np.array(
        [
            math.sqrt((x - centroid.x) * (x - centroid.x) + (y - centroid.y) * (y - centroid.y))
            for x, y in points
        ]
    )


def bands(img: Image, slides: int):
    """Cut the bounding box of the foreground into ``slides`` horizontal bands."""
    requireAtLeast("slides", slides, 1)
    xdim, ydim, cdim = img.getXDim(), img.getYDim(), img.getCDim()
    top, bottom, _, _ = booleanBBox(img)
    edges = np.linspace(top, max(bottom + 1, top), slides + 1).round().astype(int)
    pixels = img.getDoubleArray().reshape(ydim, xdim, cdim)
    for start, stop in zip(edges[:-1], edges[1:]):
        band = img.newInstance(xdim, int(stop - start), cdim)
        band.setDoubleArray(pixels[start:stop].reshape(-1))
        yield band
