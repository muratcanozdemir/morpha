"""References:

- Salembier, Oliveras and Garrido (1998), https://doi.org/10.1109/83.663500
- Najman and Couprie (2006), https://doi.org/10.1109/TIP.2006.877518
"""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image
from ._build import binary_tree, edges, merge_levels, node_per_component, pixel_array
from .ComponentTree import ComponentTree


def extremum_tree(image: Image, connectivity: int, maximum: bool) -> ComponentTree:
    values = pixel_array(image, mono=True)
    flat = values.ravel().astype(np.float64)
    p, q = edges(values.shape, connectivity)
    weight = (np.minimum if maximum else np.maximum)(flat[p], flat[q])
    parent, used, _ = binary_tree(flat.size, p, q, weight, descending=maximum)
    altitude = flat.tolist() + weight[used].tolist()
    parent, altitude = node_per_component(flat.size, *merge_levels(flat.size, parent, altitude))
    return ComponentTree(parent, altitude, values.shape, values)


class MaxTree(Algorithm):
    """The components of the upper level sets ``{f >= t}`` of a mono-channel
    image, ordered by inclusion."""

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.connectivity: int = UNSET
        self.output: ComponentTree = UNSET
        self.inputFields = "input, connectivity"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = extremum_tree(self.input, self.connectivity, maximum=True)

    @staticmethod
    def invoke(image: Image | np.ndarray, connectivity: int = 8) -> ComponentTree:
        return MaxTree().preprocess(image, connectivity)
