"""Computes the images behind the demo pages (docs/demos/*.md) with morpha itself.

Run with morpha and its ``io`` extra installed, before `zensical build`. The
results are generated, so they are not committed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from morpha import from_numpy
from morpha.algorithms.io import LoadImage, SaveImage
from morpha.algorithms.mm.gray import GClosing, GDilation, GErosion, GGradient, GOpening
from morpha.algorithms.mm.gray.connected import GAreaClosing, GAreaOpening
from morpha.algorithms.mm.gray.geo.GHMinima import GHMinima
from morpha.algorithms.segmentation import SuperposeBorders, Watershed
from morpha.util.se.FlatSE import FlatSE

DEMOS = Path(__file__).resolve().parent.parent / "docs" / "demos"
OUT = DEMOS / "img"

OPERATORS = {
    "erosion": GErosion,
    "dilation": GDilation,
    "opening": GOpening,
    "closing": GClosing,
    "gradient": GGradient,
}
ELEMENTS = {
    "disk": FlatSE.disk,
    "square": lambda radius: FlatSE.square(2 * radius + 1),
    "cross": lambda radius: FlatSE.cross(2 * radius + 1),
    "line": lambda radius: FlatSE.hLine(2 * radius + 1),
}
RADII = range(1, 9)
AREAS = [1, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]
DEPTHS = [1, 2, 4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 60]


def read(name: str) -> np.ndarray:
    return LoadImage.invoke(str(DEMOS / "input" / f"{name}.png")).to_numpy()


def write(pixels: np.ndarray, name: str) -> None:
    SaveImage.invoke(from_numpy(pixels), str(OUT / f"{name}.png"))


def morphology(image: np.ndarray) -> None:
    write(image, "camera")
    for element, make in ELEMENTS.items():
        for radius in RADII:
            se = make(radius)
            for name, operator in OPERATORS.items():
                write(operator.invoke(image, se), f"{name}-{element}-{radius}")


def area_filtering(image: np.ndarray) -> None:
    write(image, "coins")
    for name, operator in (("opening", GAreaOpening), ("closing", GAreaClosing)):
        for area in AREAS:
            filtered = operator.invoke(image, area)
            write(filtered, f"area-{name}-{area}")
            removed = np.abs(image.astype(np.int16) - filtered).astype(np.uint8)
            write(np.minimum(4 * removed.astype(np.int16), 255).astype(np.uint8),
                  f"area-{name}-{area}-removed")  # fmt: skip


def watershed(image: np.ndarray) -> dict[str, int]:
    gradient = GGradient.invoke(image, FlatSE.square(3))
    write(gradient, "watershed-gradient")
    regions = {}
    for depth in DEPTHS:
        labels = Watershed.invoke(from_numpy(GHMinima.invoke(gradient, depth)))
        write(SuperposeBorders.invoke(labels, from_numpy(image), [255]).to_numpy(),
              f"watershed-{depth}")  # fmt: skip
        regions[str(depth)] = len(np.unique(labels.getIntArray())) - 1  # 0 is the lines
    return regions


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    morphology(read("camera"))
    coins = read("coins")
    area_filtering(coins)
    (OUT / "regions.json").write_text(json.dumps(watershed(coins)))
    files = list(OUT.glob("*.png"))
    print(f"wrote {len(files)} images, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
