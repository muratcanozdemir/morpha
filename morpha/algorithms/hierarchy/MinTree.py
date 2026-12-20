"""References:

- Salembier, Oliveras and Garrido (1998), https://doi.org/10.1109/83.663500
"""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...Image import Image
from .ComponentTree import ComponentTree
from .MaxTree import extremum_tree


class MinTree(Algorithm):
    """The components of the lower level sets ``{f <= t}`` of a mono-channel
    image, ordered by inclusion."""

    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.connectivity: int | None = None
        self.output: ComponentTree | None = None
        self.inputFields = "input, connectivity"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = extremum_tree(self.input, self.connectivity, maximum=False)

    @staticmethod
    def invoke(image: Image, connectivity: int = 8) -> ComponentTree:
        return MinTree().preprocess(image, connectivity)
