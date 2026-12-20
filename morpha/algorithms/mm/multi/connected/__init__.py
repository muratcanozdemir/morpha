"""The ``morpha.algorithms.mm.multi.connected`` package."""

from .MMaxTreeIncrAttrClosing import MMaxTreeIncrAttrClosing
from .MMaxTreeIncrAttrOpening import MMaxTreeIncrAttrOpening
from .MMaxTreeNonIncrAttrClosing import MMaxTreeNonIncrAttrClosing
from .MMaxTreeNonIncrAttrOpening import MMaxTreeNonIncrAttrOpening

__all__ = [
    "MMaxTreeIncrAttrClosing",
    "MMaxTreeIncrAttrOpening",
    "MMaxTreeNonIncrAttrClosing",
    "MMaxTreeNonIncrAttrOpening",
]
