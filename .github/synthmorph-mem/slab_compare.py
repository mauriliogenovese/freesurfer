"""Compare two volumes. Usage: slab_compare.py <label> <a> <b>"""
import sys
import numpy as np
import surfa as sf

label, a, b = sys.argv[1:4]
x = sf.load_volume(a).data
y = sf.load_volume(b).data
eq = x.shape == y.shape and np.array_equal(x, y)
d = np.abs(x.astype(np.float64) - y.astype(np.float64)) if x.shape == y.shape else np.array([np.nan])
ndiff = int(np.count_nonzero(d))
extra = ''
if set(np.unique(x)) <= {0, 1} and set(np.unique(y)) <= {0, 1}:
    dice = 2 * np.logical_and(x, y).sum() / (x.sum() + y.sum())
    extra = f' dice={dice:.6f}'
print(f'COMPARE {label}: identical={eq} max_abs_diff={d.max():.6g} voxels_differing={ndiff}{extra}')
