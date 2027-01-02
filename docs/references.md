# References

The papers behind the methods. Each module listed here also names them in its
docstring. An algorithm without an entry has no single source recorded yet.

## Achanta, Estrada, Wils and Susstrunk (2008)

Salient region detection and segmentation. ICVS, 66-75. [doi:10.1007/978-3-540-79547-6_7](https://doi.org/10.1007/978-3-540-79547-6_7)

Used by `saliency.SaliencyMap`.

## Aptoula (2012)

Extending morphological covariance. Pattern Recognition 45, 4524-4535. [doi:10.1016/j.patcog.2012.06.004](https://doi.org/10.1016/j.patcog.2012.06.004)

Used by `texture.ExtendedMorphologicalCovariance`.

## Breen and Jones (1996)

Attribute openings, thinnings, and granulometries. CVIU 64, 377-389. [doi:10.1006/cviu.1996.0066](https://doi.org/10.1006/cviu.1996.0066)

Used by `mm.gray.connected.GMaxTreeIncrAttrOpening`, `mm.gray.connected.GMaxTreeNonIncrAttrOpening`, `texture.AreaGranulometry`.

## Canny (1986)

A computational approach to edge detection. IEEE TPAMI 8, 679-698. [doi:10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851)

Used by `linear.Canny`.

## Comaniciu and Meer (2002)

Mean shift: a robust approach toward feature space analysis. IEEE TPAMI 24, 603-619. [doi:10.1109/34.1000236](https://doi.org/10.1109/34.1000236)

Used by `segmentation.MeanShift`.

## Cousty and Najman (2011)

Incremental algorithm for hierarchical minimum spanning forests and saliency of watershed cuts. ISMM, 272-283. [doi:10.1007/978-3-642-21569-8_24](https://doi.org/10.1007/978-3-642-21569-8_24)

Used by `hierarchy.WatershedHierarchy`.

## Dalla Mura, Benediktsson, Waske and Bruzzone (2010)

Morphological attribute profiles for the analysis of very high resolution images. IEEE TGRS 48, 3747-3762. [doi:10.1109/TGRS.2010.2048116](https://doi.org/10.1109/TGRS.2010.2048116)

Used by `texture.AttributeProfile`.

## Douglas and Peucker (1973)

Algorithms for the reduction of the number of points required to represent a digitized line or its caricature. Cartographica 10, 112-122. [doi:10.3138/FM57-6770-U75U-7727](https://doi.org/10.3138/FM57-6770-U75U-7727)

Used by `shape.DominantPointsDetection`.

## Duda and Hart (1972)

Use of the Hough transformation to detect lines and curves in pictures. CACM 15, 11-15. [doi:10.1145/361237.361242](https://doi.org/10.1145/361237.361242)

Used by `hough.HoughTransformLine`.

## Flusser (2000)

On the independence of rotation moment invariants. Pattern Recognition 33, 1405-1410. [doi:10.1016/S0031-3203(99)00127-2](https://doi.org/10.1016/S0031-3203(99)00127-2)

Used by `statistical.InvariantMoment`.

## Geraud, Carlinet, Crozet and Najman (2013)

A quasi-linear algorithm to compute the tree of shapes of nD images. ISMM, 98-110. [doi:10.1007/978-3-642-38294-9_9](https://doi.org/10.1007/978-3-642-38294-9_9)

Used by `hierarchy.TreeOfShapes`.

## Giakoumis, Nikolaidis and Pitas (2006)

Digital image processing techniques for the detection and removal of cracks in digitized paintings. IEEE TIP 15, 178-188. [doi:10.1109/TIP.2005.860311](https://doi.org/10.1109/TIP.2005.860311)

Used by `restoration.CrackRemoval`.

## Heijmans, Buckley and Talbot (2005)

Path openings and closings. JMIV 22, 107-119. [doi:10.1007/s10851-005-4885-3](https://doi.org/10.1007/s10851-005-4885-3)

Used by `mm.binary.path.BPathOpening`, `mm.gray.path.GPathOpening`.

## Hu (1962)

Visual pattern recognition by moment invariants. IRE Trans. Information Theory 8, 179-187. [doi:10.1109/TIT.1962.1057692](https://doi.org/10.1109/TIT.1962.1057692)

Used by `statistical.InvariantMoment`.

## Huang, Kumar, Mitra, Zhu and Zabih (1997)

Image indexing using color correlograms. CVPR, 762-768. [doi:10.1109/CVPR.1997.609412](https://doi.org/10.1109/CVPR.1997.609412)

Used by `color.AutoCorrelogramHSY733`.

## Korkmaz and Aptoula (2012)

Extended morphological covariance (in Turkish). SIU. [doi:10.1109/SIU.2012.6204455](https://doi.org/10.1109/SIU.2012.6204455)

Used by `texture.ExtendedMorphologicalCovariance`.

## Lerallut, Decenciere and Meyer (2007)

Image filtering using morphological amoebas. Image and Vision Computing 25, 395-404. [doi:10.1016/j.imavis.2006.04.018](https://doi.org/10.1016/j.imavis.2006.04.018)

Used by `mm.gray.adaptive.ComputeSEs`.

## Liu, Zhang, Hou, Li and Yang (2010)

Image retrieval based on multi-texton histogram. Pattern Recognition 43, 2380-2389. [doi:10.1016/j.patcog.2010.02.012](https://doi.org/10.1016/j.patcog.2010.02.012)

Used by `texture.MultiTextonHistogram`.

## Manjunath, Ohm, Vasudevan and Yamada (2001)

Color and texture descriptors. IEEE TCSVT 11, 703-715. [doi:10.1109/76.927424](https://doi.org/10.1109/76.927424)

Used by `color.ColorStructureRGB64`.

## Maragos (1989)

Pattern spectrum and multiscale shape representation. IEEE TPAMI 11, 701-716. [doi:10.1109/34.192465](https://doi.org/10.1109/34.192465)

Used by `texture.LineGranulometry`, `texture.CircularGranulometry`.

## Mindru, Tuytelaars, Van Gool and Moons (2004)

Moment invariants for recognition under changing viewpoint and illumination. CVIU 94, 3-27. [doi:10.1016/j.cviu.2003.10.011](https://doi.org/10.1016/j.cviu.2003.10.011)

Used by `color.ColorMoments`, `color.ColorMomentInvariants`.

## Monasse and Guichard (2000)

Fast computation of a contrast-invariant image representation. IEEE TIP 9, 860-872. [doi:10.1109/83.841532](https://doi.org/10.1109/83.841532)

Used by `hierarchy.TreeOfShapes`.

## Najman and Couprie (2006)

Building the component tree in quasi-linear time. IEEE TIP 15, 3531-3539. [doi:10.1109/TIP.2006.877518](https://doi.org/10.1109/TIP.2006.877518)

Used by `hierarchy.MaxTree`, `mm.multi.connected.maxtree.MultivariateMaxTree`.

## Najman and Schmitt (1996)

Geodesic saliency of watershed contours and hierarchical segmentation. IEEE TPAMI 18, 1163-1173. [doi:10.1109/34.546254](https://doi.org/10.1109/34.546254)

Used by `hierarchy.WatershedHierarchy`.

## Otsu (1979)

A threshold selection method from gray-level histograms. IEEE TSMC 9, 62-66. [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)

Used by `segmentation.Otsu`, `segmentation.OtsuThreshold`.

## Ramer (1972)

An iterative procedure for the polygonal approximation of plane curves. CGIP 1, 244-256. [doi:10.1016/S0146-664X(72)80017-0](https://doi.org/10.1016/S0146-664X(72)80017-0)

Used by `shape.DominantPointsDetection`.

## Salembier, Oliveras and Garrido (1998)

Antiextensive connected operators for image and sequence processing. IEEE TIP 7, 555-570. [doi:10.1109/83.663500](https://doi.org/10.1109/83.663500)

Used by `mm.gray.connected.GMaxTreeNonIncrAttrOpening`, `mm.gray.connected.maxtree.MaxTree`, `hierarchy.MaxTree`, `hierarchy.MinTree`.

## Soille (2008)

Constrained connectivity for hierarchical image partitioning and simplification. IEEE TPAMI 30, 1132-1145. [doi:10.1109/TPAMI.2007.70817](https://doi.org/10.1109/TPAMI.2007.70817)

Used by `hierarchy.AlphaTree`, `hierarchy.OmegaTree`, `flatzones.gray.GrayQFZ`, `flatzones.angular.AngularQFZ`, `flatzones.multi.QFZMultiMarginal`, `flatzones.color.ColorQFZRGBMarginal`.

## Stehling, Nascimento and Falcao (2002)

A compact and efficient image retrieval approach based on border/interior pixel classification. CIKM, 102-109. [doi:10.1145/584792.584812](https://doi.org/10.1145/584792.584812)

Used by `color.BIC`.

## Teague (1980)

Image analysis via the general theory of moments. JOSA 70, 920. [doi:10.1364/JOSA.70.000920](https://doi.org/10.1364/JOSA.70.000920)

Used by `statistical.ZernikeMoment`, `shape.ZernikeMoments`.

## Vincent (1993)

Morphological grayscale reconstruction in image analysis: applications and efficient algorithms. IEEE TIP 2, 176-201. [doi:10.1109/83.217222](https://doi.org/10.1109/83.217222)

Used by `mm.gray.geo.FastGrayReconstruction`, `mm.multi.geo.MFastReconstruction`.

## Vincent (1994)

Morphological area openings and closings for grey-scale images. Shape in Picture, 197-208. [doi:10.1007/978-3-662-03039-4_13](https://doi.org/10.1007/978-3-662-03039-4_13)

Used by `mm.gray.connected.GAreaOpening`, `mm.gray.connected.GAreaClosing`.

## Vincent and Soille (1991)

Watersheds in digital spaces: an efficient algorithm based on immersion simulations. IEEE TPAMI 13, 583-598. [doi:10.1109/34.87344](https://doi.org/10.1109/34.87344)

Used by `segmentation.Watershed`.
