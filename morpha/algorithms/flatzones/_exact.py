"""Flat zones: the alpha-connected components for alpha = 0."""

from __future__ import annotations

from ..._validate import neighbourhood
from ...Image import Image
from ...IntegerImage import IntegerImage
from ..hierarchy.AlphaTree import AlphaTree
from ._constrained import relabel


def exact_zones(image: Image, connectivity: int) -> IntegerImage:
    """Label the connected regions of identical value of ``image``."""
    neighbourhood(connectivity)
    zones = relabel(AlphaTree.invoke(image, connectivity).cut(0).to_numpy() + 1)
    output = IntegerImage(image.getXDim(), image.getYDim(), 1)
    output.setIntArray(zones.reshape(-1))
    return output
