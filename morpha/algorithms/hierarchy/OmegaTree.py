"""References:

- Soille (2008), https://doi.org/10.1109/TPAMI.2007.70817
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image
from .AlphaTree import AlphaTree
from ._build import merge_levels
from .ComponentTree import ComponentTree


class OmegaTree(Algorithm):
    """Constrained connectivity (Soille): the alpha-components ordered by their
    value range, the largest max - min over the channels. A node's altitude is
    that range, so ``tree.cut(w)`` gives the largest alpha-components, alpha at
    most ``w``, whose range is at most ``w``."""

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.connectivity: int = UNSET
        self.output: ComponentTree = UNSET
        self.inputFields = "input, connectivity"
        self.outputFields = "output"

    def execute(self) -> None:
        alpha = AlphaTree.invoke(self.input, self.connectivity)
        values = alpha.values.reshape(alpha.leaves, -1).astype(np.float64)
        spread = alpha.accumulate(values, np.maximum) - alpha.accumulate(values, np.minimum)
        parent, altitude = merge_levels(
            alpha.leaves, alpha.parent.tolist(), spread.max(axis=1).tolist()
        )
        self.output = ComponentTree(parent, altitude, alpha.shape, alpha.values)

    @staticmethod
    def invoke(image: Image | np.ndarray, connectivity: int = 8) -> ComponentTree:
        return OmegaTree().preprocess(image, connectivity)
