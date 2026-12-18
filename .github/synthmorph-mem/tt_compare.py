"""Compare the outputs of two runs of a tool (directories), file by file.

Usage: python tt_compare.py <case> <label a> <label b> <dir a> <dir b>
Prints CSV lines: case,a,b,file,kind,metric,value

Volumes (.mgz, .nii, .nii.gz): integer data are compared as label maps (fraction of
identical voxels, mean and minimum Dice over the labels), float data as images (max
and mean absolute difference, max difference relative to the max of a, correlation).
FreeSurfer surfaces (no extension, e.g. lh.white): vertex distances. Other files:
identical bytes or not. Only needs numpy and nibabel.
"""
import os
import sys

import numpy as np
import nibabel as nib

case, la, lb, da, db = sys.argv[1:6]


def emit(f, kind, metric, value):
    if isinstance(value, float):
        value = f'{value:.6g}'
    print(f'{case},{la},{lb},{f},{kind},{metric},{value}')


def load_volume(path):
    img = nib.load(path)
    return np.asanyarray(img.dataobj)


def compare_volume(f, a, b):
    if a.shape != b.shape:
        emit(f, 'volume', 'shape_mismatch', f'{a.shape} vs {b.shape}')
        return
    def is_labels(x):
        if np.issubdtype(x.dtype, np.integer):
            return True
        # label maps saved as float (e.g. mri_synthseg)
        return bool(np.all(np.mod(x[::3, ::3, ::3], 1) == 0)) and np.unique(x[::3, ::3, ::3]).size < 2000

    if is_labels(a) and is_labels(b):
        a, b = a.astype(np.int64), b.astype(np.int64)
        emit(f, 'labels', 'frac_equal', float(np.mean(a == b)))
        labels = np.union1d(np.unique(a), np.unique(b))
        labels = labels[labels != 0]
        dice = []
        for lab in labels:
            x, y = a == lab, b == lab
            s = x.sum() + y.sum()
            if s:
                dice.append(2.0 * np.logical_and(x, y).sum() / s)
        if dice:
            emit(f, 'labels', 'mean_dice', float(np.mean(dice)))
            emit(f, 'labels', 'min_dice', float(np.min(dice)))
            emit(f, 'labels', 'n_labels', len(dice))
        # a label map with few labels is a segmentation; otherwise (e.g. an integer-valued
        # synthetic image) the image metrics below are the meaningful ones
        if len(labels) <= 200:
            return
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    if na.any() or nb.any():
        emit(f, 'image', 'nan_voxels_a', int(na.sum()))
        emit(f, 'image', 'nan_mismatch', int((na != nb).sum()))
    ok = ~(na | nb)
    a1, b1 = a[ok], b[ok]
    if a1.size == 0:
        emit(f, 'image', 'identical', bool(np.array_equal(a, b, equal_nan=True)))
        return
    d = np.abs(a1 - b1)
    scale = max(np.abs(a1).max(), 1e-12)
    emit(f, 'image', 'max_abs', float(d.max()))
    emit(f, 'image', 'mean_abs', float(d.mean()))
    emit(f, 'image', 'max_rel', float(d.max() / scale))
    if a1.std() > 0 and b1.std() > 0:
        emit(f, 'image', 'corr', float(np.corrcoef(a1, b1)[0, 1]))
    emit(f, 'image', 'identical', bool(np.array_equal(a, b, equal_nan=True)))


def compare_surface(f, pa, pb):
    va, fa = nib.freesurfer.read_geometry(pa)
    vb, fb = nib.freesurfer.read_geometry(pb)
    if va.shape != vb.shape or not np.array_equal(fa, fb):
        emit(f, 'surface', 'topology_mismatch', f'{va.shape} vs {vb.shape}')
        return
    dist = np.linalg.norm(va - vb, axis=1)
    emit(f, 'surface', 'max_dist_mm', float(dist.max()))
    emit(f, 'surface', 'mean_dist_mm', float(dist.mean()))
    emit(f, 'surface', 'identical', bool(np.array_equal(va, vb)))


files = []
for root, _, names in os.walk(da):
    for n in names:
        files.append(os.path.relpath(os.path.join(root, n), da))
if not files:
    emit('-', 'none', 'no_outputs_in_a', 1)
for f in sorted(files):
    pa, pb = os.path.join(da, f), os.path.join(db, f)
    if os.path.islink(pa):
        continue
    if not os.path.exists(pb):
        emit(f, 'missing', 'missing_in_b', 1)
        continue
    try:
        if f.endswith(('.mgz', '.nii', '.nii.gz', '.mgh')):
            compare_volume(f, load_volume(pa), load_volume(pb))
            continue
        try:  # FreeSurfer surface (lh.white, *.srf, ...)?
            compare_surface(f, pa, pb)
            continue
        except Exception:
            pass
        with open(pa, 'rb') as x, open(pb, 'rb') as y:
            emit(f, 'bytes', 'identical', x.read() == y.read())
    except Exception as e:
        emit(f, 'error', type(e).__name__, str(e).replace(',', ';')[:200])
