# Morpha

Image processing for Python: mathematical morphology, flat zones, component trees
and hierarchies, segmentation, colour, shape, texture and statistics, with a few hot loops in Rust.

**Documentation: <https://muratcanozdemir.github.io/morpha/>**

## Install

Requires Python 3.12+ and NumPy 2.0+.

```sh
pip install morpha
```

Wheels cover Linux (x86_64, aarch64) and Windows (x64), and need no Rust.
macOS is not supported. To build from source (on another platform, or to
install the unreleased `main`) you need a [Rust toolchain](https://rustup.rs/):

```sh
pip install "morpha @ git+https://github.com/muratcanozdemir/morpha"
```

## Quick start

Images are `ByteImage`, `DoubleImage`, `IntegerImage` or `BooleanImage`. Each
algorithm is a class with a static `invoke(...)`. Pixel arrays are flat,
indexed `x + xdim * y` (times `cdim` for colour).

<!-- --8<-- [start:quickstart] -->
```python
import numpy as np
from morpha.ByteImage import ByteImage
from morpha.algorithms.mm.gray import GGradient
from morpha.algorithms.segmentation import OtsuThreshold
from morpha.util.se.FlatSE import FlatSE

# A 32x32 grayscale image: a bright square on a dark background.
pixels = np.zeros((32, 32), dtype=np.int64)
pixels[8:24, 8:24] = 200
img = ByteImage(32, 32)
img.setByteArray(pixels.ravel())  # flat index = x + 32 * y

edges = GGradient.invoke(img, FlatSE.square(3))  # morphological gradient
mask = OtsuThreshold.invoke(edges)  # BooleanImage

print(mask.getXYBoolean(8, 8), mask.getXYBoolean(16, 16))  # True False
```
<!-- --8<-- [end:quickstart] -->

## NumPy and image files

`morpha.from_numpy` takes a `(height, width)` or `(height, width, channels)`
array, and `to_numpy()` or `np.asarray` gives one back; both copy. Reading and
writing PNG, JPEG, TIFF and other files needs Pillow:

```sh
pip install "morpha[io]"
```

<!-- --8<-- [start:io] -->
```python
import numpy as np
from morpha import from_numpy
from morpha.algorithms.io import LoadImage, SaveImage

pixels = np.zeros((32, 48), dtype=np.uint8)  # 32 rows, 48 columns
pixels[8:24, 8:40] = 200

SaveImage.invoke(from_numpy(pixels), "square.png")
img = LoadImage.invoke("square.png")  # ByteImage

print(img.getXDim(), img.getYDim(), np.array_equal(img.to_numpy(), pixels))  # 48 32 True
```
<!-- --8<-- [end:io] -->

Every `invoke` also takes arrays directly, and then returns arrays:

<!-- --8<-- [start:arrays] -->
```python
import numpy as np
from morpha.algorithms.mm.gray import GDilation
from morpha.util.se.FlatSE import FlatSE

pixels = np.zeros((5, 7), dtype=np.uint8)
pixels[2, 3] = 200

print(GDilation.invoke(pixels, FlatSE.square(3)).sum())  # 1800
```
<!-- --8<-- [end:arrays] -->

The annotations say the same, so a type checker infers an array from an array and an
image from an image; pass both images of a two-image operator as the same kind to keep
it that way.

The dtype is read as by `from_numpy`: pass 16-bit intensities as floats, such as
`array / 65535`. Histograms, Otsu, equalization and area openings and closings
work on 256 grey levels unless given `levels=65536`; the component trees of
`morpha.algorithms.hierarchy` always use the values as they are.

## Component trees

`morpha.algorithms.hierarchy` builds max-trees, min-trees, trees of shapes,
alpha- and omega-trees and hierarchical watersheds as one `ComponentTree`, with
attributes to filter on and cuts to label.

<!-- --8<-- [start:trees] -->
```python
import numpy as np
from morpha import from_numpy
from morpha.algorithms.hierarchy import AlphaTree, TreeOfShapes

pixels = np.zeros((20, 20), dtype=np.uint8)
pixels[2:12, 2:12] = 200  # a large square ...
pixels[5:7, 5:7] = 0  # ... with a small hole
pixels[15:17, 15:17] = 90  # and a small square
image = from_numpy(pixels)

tree = TreeOfShapes.invoke(image)  # bright and dark shapes alike
large = tree.reconstruct(tree.area() >= 20).to_numpy()  # drop the small ones
labels = AlphaTree.invoke(image).cut(0).to_numpy()  # flat zones

print(large[5, 5], large[15, 15], labels.max() + 1)  # 200 0 4
```
<!-- --8<-- [end:trees] -->

## Develop

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain.

```sh
uv sync                  # builds the Rust extension
uv run pytest
uv run ruff check .
uv run mypy
cargo clippy --all-targets -- -D warnings
python3 scripts/gen_api_docs.py && uv run --group docs zensical serve
```

`MORPHA_PURE_PYTHON=1` runs without the Rust extension;
`MORPHA_REQUIRE_NATIVE=1` fails if it cannot be loaded.

`uv run --group test python scripts/benchmark.py` times common operators beside
SciPy, scikit-image and Higra.

The tests stand on their own: `tests/test_definitions_*.py` and
`tests/test_correctness.py` check algorithms against brute-force versions of their
definitions and the laws they must obey, `tests/test_correct_rounding.py` checks
the elementary functions against high-precision references, and
`tests/test_every_algorithm.py` runs every algorithm on every kind of image.
`tests/test_ground_truth_*.py` compare results with NumPy, SciPy, scikit-image,
scikit-learn, NetworkX, Higra, mahotas and Pillow (skipped where these are not installed;
`MORPHA_REQUIRE_GROUND_TRUTH=1` fails instead).

## Release

[release-please](https://github.com/googleapis/release-please) manages versions
from [conventional commit](https://www.conventionalcommits.org/) messages on
`main`. Merging its release PR tags `vX.Y.Z`, then builds, tests and attaches
the wheels and sdist to the GitHub release and publishes them to PyPI. The
PyPI upload waits for a maintainer to approve the `pypi` environment.

## Layout

```
morpha/    the library
src/       Rust kernels, built as morpha._native
tests/     tests and fixtures
docs/      documentation site
scripts/   generators for the API pages and third-party notices
notices/   license texts for the third-party notices
```

## License

MIT, see [LICENSE](https://github.com/muratcanozdemir/morpha/blob/main/LICENSE). Notices for code compiled into the extension are in
[`THIRD_PARTY_NOTICES`](https://github.com/muratcanozdemir/morpha/blob/main/THIRD_PARTY_NOTICES).
