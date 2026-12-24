"""Mean-shift segmentation in the joint spatial-range domain, with a flat kernel.

Every pixel climbs from its own position and L*u*v* colour to a mode: the mean of the pixels
within ``spatial`` pixels and ``band`` colour units of where it stands. Modes closer than both
are grouped, and regions below ``minimum`` pixels then join the neighbouring region of the
closest colour. Each region takes the mean colour of its pixels.

References:

- Comaniciu and Meer (2002), https://doi.org/10.1109/34.1000236
"""

from __future__ import annotations

import heapq

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ... import _accel
from ..._numerics import det_pow_arr, round_half_up_arr
from ..._validate import requireByteRange
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..conversion.RGB2XYZ import RGB2XYZ

_ITERATIONS = 100


def _luv(image: Image) -> np.ndarray:
    """CIE L*u*v* (D65 white) of an sRGB image, one row per pixel."""
    X, Y, Z = RGB2XYZ.invoke(image).getDoubleArray().reshape(-1, 3).T
    L = np.where(Y > 0.008856, 116.0 * det_pow_arr(np.maximum(Y, 0.0), 1.0 / 3.0) - 16.0, 903.3 * Y)
    total = X + 15.0 * Y + 3.0 * Z
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(total > 0, 13.0 * L * (4.0 * X / total - 0.19783982), 0.0)
        v = np.where(total > 0, 13.0 * L * (9.0 * Y / total - 0.46833630), 0.0)
    return np.stack([L, u, v], axis=1)


def _find(root: list[int], n: int) -> int:
    while root[n] != n:
        root[n] = root[root[n]]
        n = root[n]
    return n


def _modes(colors: np.ndarray, width: int, height: int, spatial: float, band: float):
    """Where each pixel's climb ends: its position ``(y, x)`` and its colour."""
    native = _accel.native
    if native is not None:
        out = native.mean_shift_modes(colors.tobytes(), width, height, spatial, band)
        positions, modes = (np.frombuffer(b, dtype=np.float64) for b in out)
        return positions.reshape(-1, 2), modes.reshape(-1, 3)
    n = width * height
    positions = np.stack(np.divmod(np.arange(n), width), axis=1).astype(np.float64)
    modes = colors.copy()
    reach = int(min(spatial, max(width, height))) + 1  # none is farther away
    active = np.arange(n)
    for _ in range(_ITERATIONS):
        if active.size == 0:
            break
        here, color = positions[active], modes[active]
        base = np.floor(here + 0.5).astype(np.int64)
        count = np.zeros(active.size)
        place = np.zeros((active.size, 2))
        tone = np.zeros((active.size, 3))
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                y, x = base[:, 0] + dy, base[:, 1] + dx
                inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
                inside &= np.square(y - here[:, 0]) + np.square(x - here[:, 1]) <= spatial * spatial
                index = np.where(inside, y * width + x, 0)
                inside &= np.square(colors[index] - color).sum(axis=1) <= band * band
                count += inside
                place[inside] += np.stack([y[inside], x[inside]], axis=1)
                tone[inside] += colors[index[inside]]
        found = count > 0  # a mean of two far clusters can have nothing near it
        place = np.where(found[:, None], place / np.maximum(count, 1)[:, None], here)
        tone = np.where(found[:, None], tone / np.maximum(count, 1)[:, None], color)
        moved = np.square(place - here).sum(axis=1) / (spatial * spatial)
        moved += np.square(tone - color).sum(axis=1) / (band * band)
        positions[active], modes[active] = place, tone
        active = active[moved > 1e-4]
    return positions, modes


def _group(positions: np.ndarray, modes: np.ndarray, spatial: float, band: float) -> np.ndarray:
    """A label per pixel; modes closer than both bandwidths share it, also through others."""
    rounded = np.round(np.concatenate([positions, modes], axis=1), 2)
    points, inverse = np.unique(rounded, axis=0, return_inverse=True)
    cells: dict[tuple[int, int], list[int]] = {}
    for i, (y, x) in enumerate(np.floor(points[:, :2] / spatial).astype(np.int64).tolist()):
        cells.setdefault((y, x), []).append(i)
    root = list(range(len(points)))
    for (y, x), members in cells.items():
        near = [j for v in (-1, 0, 1) for u in (-1, 0, 1) for j in cells.get((y + v, x + u), ())]
        others = points[near]
        for i in members:
            close = np.asarray(near) > i  # each pair once
            close &= np.square(others[:, :2] - points[i, :2]).sum(axis=1) <= spatial * spatial
            close &= np.square(others[:, 2:] - points[i, 2:]).sum(axis=1) <= band * band
            for k in np.flatnonzero(close).tolist():
                a, b = _find(root, i), _find(root, near[k])
                if a != b:
                    root[max(a, b)] = min(a, b)
    labels = np.array([_find(root, i) for i in range(len(points))])
    return labels[inverse.reshape(-1)]


def _prune(labels: np.ndarray, colors: np.ndarray, width: int, minimum: int) -> np.ndarray:
    """Splits the labels into 8-connected regions and merges those below ``minimum`` pixels,
    smallest first, into the adjacent region of the closest mean colour."""
    index = np.arange(labels.size).reshape(-1, width)
    pairs = [
        (index[:, :-1], index[:, 1:]),
        (index[:-1, :], index[1:, :]),
        (index[:-1, :-1], index[1:, 1:]),
        (index[:-1, 1:], index[1:, :-1]),
    ]
    p = np.concatenate([a.ravel() for a, _ in pairs])
    q = np.concatenate([b.ravel() for _, b in pairs])
    root = list(range(labels.size))
    same = labels[p] == labels[q]
    for a, b in zip(p[same].tolist(), q[same].tolist()):
        a, b = _find(root, a), _find(root, b)
        if a != b:
            root[max(a, b)] = min(a, b)
    region = [_find(root, i) for i in range(labels.size)]

    size: dict[int, int] = {}
    total: dict[int, np.ndarray] = {}
    for i, r in enumerate(region):
        size[r] = size.get(r, 0) + 1
        total[r] = total.get(r, 0) + colors[i]
    adjacent: dict[int, set[int]] = {r: set() for r in size}
    for a, b in zip(p.tolist(), q.tolist()):
        if region[a] != region[b]:
            adjacent[region[a]].add(region[b])
            adjacent[region[b]].add(region[a])

    queue = sorted((s, r) for r, s in size.items() if s < minimum)
    heapq.heapify(queue)
    while queue:
        s, r = heapq.heappop(queue)
        if r not in size or size[r] != s or not adjacent[r]:
            continue
        mean = total[r] / s
        into = min(adjacent[r], key=lambda o: (np.square(total[o] / size[o] - mean).sum(), o))
        size[into] += size.pop(r)
        total[into] = total[into] + total.pop(r)
        root[r] = into
        for o in adjacent.pop(r):
            adjacent[o].discard(r)
            if o != into:
                adjacent[o].add(into)
                adjacent[into].add(o)
        if size[into] < minimum:
            heapq.heappush(queue, (size[into], into))
    return np.array([_find(root, r) for r in region])


class MeanShift(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.spatial: float = UNSET
        self.band: float = UNSET
        self.minimum: int = UNSET
        self.inputFields = "input, spatial, band, minimum"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 3:
            raise GlobalException("Only color images are supported")
        if not (0 < self.spatial < np.inf and 0 < self.band < np.inf):
            raise GlobalException("The bandwidths must be positive and finite")
        requireByteRange(self.input)
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        colors = _luv(self.input)
        positions, modes = _modes(colors, xdim, ydim, self.spatial, self.band)
        labels = _group(positions, modes, self.spatial, self.band)
        if self.minimum > 1:
            labels = _prune(labels, colors, xdim, self.minimum)
        _, labels = np.unique(labels, return_inverse=True)
        labels = labels.reshape(-1)
        rgb = self.input.getByteArray().reshape(-1, 3)
        means = np.stack(
            [np.bincount(labels, weights=rgb[:, c]) / np.bincount(labels) for c in range(3)], axis=1
        )
        self.output = ByteImage(xdim, ydim, 3)
        self.output.setByteArray(round_half_up_arr(means)[labels].reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, spatial: float, band: float, minimum: int = 1) -> AnyImage:
        return MeanShift().preprocess(image, spatial, band, minimum)
