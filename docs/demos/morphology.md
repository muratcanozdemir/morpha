---
hide:
  - navigation
  - toc
---

# Morphology

Grey-level erosion, dilation, opening, closing and gradient with a structuring element of your choice. Every picture was computed by morpha when this site was built.

<div data-demo="morphology"></div>
<link rel="stylesheet" href="demo.css">
<script src="demo.js"></script>

```python
from morpha.algorithms.mm.gray import GOpening
from morpha.util.se.FlatSE import FlatSE

opened = GOpening.invoke(image, FlatSE.disk(5))  # image: a (height, width) uint8 array
```

Input: "camera", by Lav Varshney, CC0, as shipped with scikit-image.
