"""The formula therefore reduces to exactly ``Moment(momentX, momentY)`` (raw, not centred).

**Vectorization note**: since ``centroidX``/``centroidY`` never leave ``0.0``, ``(x + 1 -
centroidX[c])`` is exactly ``(x + 1)`` for every channel -- so the main loop is not just
mathematically but *computationally* identical to ``Moment``'s, and reuses the same
vectorized ``_momentAllChannels`` helper (see ``Moment.py``) rather than duplicating the
weight-grid vectorization here. The ``m00``/``m01``/``m10``/``jdiv`` calls above are
dead-store computations with no effect on ``self.output``.
"""

from __future__ import annotations

import traceback

from ..._numerics import jdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from .Moment import Moment, _momentAllChannels


class CentralMoment(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.momentX: int | None = None
        self.momentY: int | None = None
        self.inputFields = "input, momentX, momentY"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()

        m00 = Moment.invoke(self.input, 0, 0)
        m01 = Moment.invoke(self.input, 0, 1)
        m10 = Moment.invoke(self.input, 1, 0)

        for c in range(cdim):
            m10[c] = jdiv(m10[c], m00[c])
            m01[c] = jdiv(m01[c], m00[c])

        # centroidX/centroidY are always 0.0 here (known bug -- see
        # docstring above), so this reduces exactly to Moment(momentX,
        # momentY) for every channel.
        self.output = _momentAllChannels(self.input, self.momentX, self.momentY)

    @staticmethod
    def invoke(input: Image, momentX: int, momentY: int) -> list[float] | None:
        try:
            return CentralMoment().preprocess(input, momentX, momentY)
        except GlobalException:
            traceback.print_exc()
        return None
