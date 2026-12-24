---
hide:
  - navigation
  - toc
---

# Area filtering

An area opening removes the bright components of the max-tree that are smaller than the threshold, and an area closing the dark ones. Unlike an opening with a structuring element, it leaves the outlines of what remains untouched.

<div data-demo="area"></div>
<link rel="stylesheet" href="demo.css">
<script src="demo.js"></script>

```python
from morpha.algorithms.mm.gray.connected import GAreaOpening

filtered = GAreaOpening.invoke(image, 640)
```

Input: "coins", from the Brooklyn Museum, no known copyright restrictions, as shipped with scikit-image.
