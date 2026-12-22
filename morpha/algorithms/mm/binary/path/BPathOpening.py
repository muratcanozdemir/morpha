"""Path opening: keep a foreground pixel only if it lies on a path of at least ``length``
foreground pixels in one of four orientations (vertical, horizontal and the two diagonals).
Each step of a path goes to one of the three neighbours ahead in that orientation.

With ``up(p)`` the longest path reaching a foreground pixel from behind and ``down(p)`` from
ahead, the longest path through it has ``up(p) + 1 + down(p)`` pixels.

References:

- Heijmans, Buckley and Talbot (2005), https://doi.org/10.1007/s10851-005-4885-3
"""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from ..... import _accel
from .....Algorithm import Algorithm
from .....BooleanImage import BooleanImage
from .....Image import Image


def path_run_lengths(mask: list[bool], xdim: int, ydim: int) -> list[int]:
    """Per-pixel path run lengths in the 4 directions, from a flat
    foreground mask (index ``x + xdim * y``). Returns ``4 * xdim * ydim``
    ints: the SN, WE, SWNE and NWSE arrays one after another, each holding
    ``up + 1 + down`` for foreground pixels and 0 for background.
    """
    n = xdim * ydim
    out = [0] * (4 * n)

    def fg(x: int, y: int) -> bool:
        return mask[x + xdim * y]

    def get(a: list[int], x: int, y: int) -> int:
        # Out-of-image neighbours count as 0.
        if 0 <= x < xdim and 0 <= y < ydim:
            return a[x + xdim * y]
        return 0

    def run(neigh, order) -> list[int]:
        a = [0] * n
        for y, x in order:
            if fg(x, y):
                a[x + xdim * y] = 1 + max(get(a, x + dx, y + dy) for dx, dy in neigh)
        return a

    ys_up = range(ydim)
    ys_down = range(ydim - 1, -1, -1)
    xs_up = range(xdim)
    xs_down = range(xdim - 1, -1, -1)

    def rows(ys, xs):
        return [(y, x) for y in ys for x in xs]

    def cols(xs, ys):
        return [(y, x) for x in xs for y in ys]

    directions = [
        # SN: upward reads row y+1, downward reads row y-1.
        (
            run([(-1, 1), (0, 1), (1, 1)], rows(ys_down, xs_up)),
            run([(-1, -1), (0, -1), (1, -1)], rows(ys_up, xs_up)),
        ),
        # WE: upward reads column x-1, downward reads column x+1.
        (
            run([(-1, -1), (-1, 0), (-1, 1)], cols(xs_up, ys_up)),
            run([(1, -1), (1, 0), (1, 1)], cols(xs_down, ys_up)),
        ),
        # SWNE: upward reads (x, y-1), (x+1, y-1), (x+1, y).
        (
            run([(0, -1), (1, -1), (1, 0)], rows(ys_up, xs_down)),
            run([(-1, 0), (-1, 1), (0, 1)], rows(ys_down, xs_up)),
        ),
        # NWSE: upward reads (x, y-1), (x-1, y-1), (x-1, y).
        (
            run([(0, -1), (-1, -1), (-1, 0)], rows(ys_up, xs_up)),
            run([(1, 0), (1, 1), (0, 1)], rows(ys_down, xs_down)),
        ),
    ]
    for d, (up, down) in enumerate(directions):
        base = d * n
        for i in range(n):
            if mask[i]:
                out[base + i] = up[i] + down[i] - 1
    return out


class BPathOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.length: int = UNSET
        self.inputFields = "input,length"
        self.outputFields = "output"

        self.xdim = 0
        self.ydim = 0

    def execute(self) -> None:
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        n, cdim = self.xdim * self.ydim, self.input.getCDim()
        pixels = self.input.getBooleanArray().reshape(n, cdim)
        opened = np.zeros((n, cdim), dtype=bool)
        native = _accel.native
        for c in range(cdim):
            mask = pixels[:, c]
            if native is not None:
                raw = native.path_run_lengths(mask.astype(np.uint8).tobytes(), self.xdim, self.ydim)
                lengths = np.frombuffer(raw, dtype="<u4").astype(np.int64)
            else:
                lengths = np.asarray(path_run_lengths(mask.tolist(), self.xdim, self.ydim))
            longest = lengths.reshape(4, n).max(axis=0)
            opened[:, c] = (longest > 0) & (longest >= self.length)
        self.output = BooleanImage(self.input, False)
        self.output.setBooleanArray(opened.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage, length: int) -> AnyImage:
        return BPathOpening().preprocess(image, length)
