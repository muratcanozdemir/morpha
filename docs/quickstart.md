# Quick start

Images are `ByteImage`, `DoubleImage`, `IntegerImage` or `BooleanImage`. Each
algorithm is a class with a static `invoke(...)`. Pixel arrays are flat,
indexed `x + xdim * y` (times `cdim` for colour).

--8<-- "README.md:quickstart"
