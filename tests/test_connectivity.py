"""``connectivity=4`` or ``8`` on watershed, flat zones and labelling."""

import numpy as np
import pytest

from morpha import GlobalException, Point, from_numpy
from morpha.algorithms.flatzones.angular import AngularQFZ
from morpha.algorithms.flatzones.color import ColorFZRGB, ColorQFZRGBMarginal
from morpha.algorithms.flatzones.gray import GrayFZ, GrayFZ2, GrayQFZ, GrayQFZLocalRanges
from morpha.algorithms.flatzones.multi import QFZMultiMarginal
from morpha.algorithms.geometric import KeepLargestCC
from morpha.algorithms.segmentation import MarkerBasedWatershed, Watershed
from morpha.algorithms.shape import ConnectedComponentFromSeed, ConnectedComponents

# Two squares that touch only at a corner.
DIAGONAL = np.kron(np.eye(2, dtype=np.uint8), np.ones((2, 2), np.uint8)) * 200
COLOUR = np.dstack([DIAGONAL] * 3)
MASK = DIAGONAL > 0

# Each returns the number of regions; the background is two pieces under 4-connectivity.
ZONES = {
    "GrayFZ": lambda c: GrayFZ.invoke(DIAGONAL, c).max(),
    "GrayFZ2": lambda c: len(GrayFZ2.invoke(from_numpy(DIAGONAL), c)),
    "GrayQFZ": lambda c: GrayQFZ.invoke(DIAGONAL, 0, 0, c).max(),
    "ColorFZRGB": lambda c: ColorFZRGB.invoke(COLOUR, c).max(),
    "ColorQFZRGBMarginal": lambda c: ColorQFZRGBMarginal.invoke(COLOUR, 0, 0, c).max(),
    "QFZMultiMarginal": lambda c: QFZMultiMarginal.invoke(COLOUR, 0, 0, c).max(),
    "AngularQFZ": lambda c: AngularQFZ.invoke(DIAGONAL / 800, 0.1, 0.1, c).max(),
}


@pytest.mark.parametrize("name", ZONES)
def test_flat_zones(name):
    assert (ZONES[name](4), ZONES[name](8)) == (4, 2)


@pytest.mark.parametrize("connectivity, components, size", [(4, 2, 4), (8, 1, 8)])
def test_foreground_labelling(connectivity, components, size):
    image = from_numpy(MASK)
    assert len(ConnectedComponents.invoke(image, connectivity)) == components
    assert len(ConnectedComponentFromSeed.invoke(image, Point(0, 0), connectivity)) == size
    assert KeepLargestCC.invoke(MASK, connectivity).sum() == size


def test_local_ranges_accepts_connectivity():
    assert GrayQFZLocalRanges.invoke(DIAGONAL, 0, 0, 4).shape == DIAGONAL.shape


@pytest.mark.parametrize("watershed", [Watershed, MarkerBasedWatershed])
def test_watershed_connectivity(watershed):
    # Two basins of level 0 that touch at a corner.
    image = np.where(MASK, 0, 9).astype(np.uint8)
    basins = [watershed.invoke(image, c)[MASK] for c in (4, 8)]
    assert [len(set(labels.tolist())) for labels in basins] == [2, 1]


@pytest.mark.parametrize(
    "invoke", [*ZONES.values(), lambda c: Watershed.invoke(DIAGONAL, c)]
)
def test_other_values_are_rejected(invoke):
    with pytest.raises(GlobalException, match="connectivity"):
        invoke(6)
