"""Morphology with non-flat structuring functions."""

from .GNFClosing import GNFClosing
from .GNFDilation import GNFDilation
from .GNFErosion import GNFErosion
from .GNFOpening import GNFOpening

__all__ = ["GNFClosing", "GNFDilation", "GNFErosion", "GNFOpening"]
