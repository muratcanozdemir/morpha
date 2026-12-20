# Quick start

Images are `ByteImage`, `DoubleImage`, `IntegerImage` or `BooleanImage`. Each
algorithm is a class with a static `invoke(...)`. Pixel arrays are flat,
indexed `x + xdim * y` (times `cdim` for colour).

--8<-- "README.md:quickstart"

## NumPy and image files

`from_numpy` and `to_numpy` convert to and from `(height, width[, channels])`
arrays. Image files need `pip install "morpha[io]"`.

--8<-- "README.md:io"

Every `invoke` also takes arrays directly, and then returns arrays:

--8<-- "README.md:arrays"

The dtype of an array picks the image class, and `LoadImage` chooses by the
file's sample type: see the [core](api/core.md) and [io](api/io.md) references.

## Component trees

Filter and segment through a tree of the image's components, described in the
[hierarchy reference](api/hierarchy.md).

--8<-- "README.md:trees"
