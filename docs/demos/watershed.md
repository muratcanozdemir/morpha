---
hide:
  - navigation
  - toc
---

# Watershed

The watershed of the gradient cuts the picture along its edges. Removing shallow minima first, by reconstruction, leaves fewer and larger regions.

<div data-demo="watershed"></div>
<link rel="stylesheet" href="demo.css">
<script src="demo.js"></script>

```python
from morpha.algorithms.mm.gray import GGradient
from morpha.algorithms.mm.gray.geo.GHMinima import GHMinima
from morpha.algorithms.segmentation import SuperposeBorders, Watershed
from morpha.util.se.FlatSE import FlatSE

gradient = GGradient.invoke(image, FlatSE.square(3))
labels = Watershed.invoke(GHMinima.invoke(gradient, 30))  # 0 marks the lines
bordered = SuperposeBorders.invoke(labels, image, [255])
```

Input: "coins", from the Brooklyn Museum, no known copyright restrictions, as shipped with scikit-image.
