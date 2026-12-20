"""Compares the objects that CompareTorch has written with scikit-image: the cores (objects - borders) and a watershed.
Arguments: output.npy, the channels of the objects and borders, and so on for the next model."""
import sys, numpy as np
from skimage.measure import label
from skimage.segmentation import watershed

for f, o, b in zip(*[iter(sys.argv[1:])] * 3):
    a = np.load(f)[0]; o, b = a[int(o)], a[int(b)]
    mine = np.fromfile(f + '.labels', '<i4').reshape(b.shape)
    ref = watershed(b, label((o > .5) & (o - b > .5)), mask=o > .5)
    size = np.bincount(ref.ravel()); ref[size[ref] < 20] = 0
    n = len(np.unique(ref)) - 1
    # the numbers may differ: for each object of the reference the one that covers it
    other = 0
    for l in np.unique(ref)[1:]:
        v = np.bincount(mine[ref == l]); other += (ref == l).sum() - v.max()
    other += ((ref == 0) != (mine == 0)).sum()
    print(f, 'scikit-image', n, 'plugin', mine.max(), 'objects, pixels that differ', other, 'of', b.size)
