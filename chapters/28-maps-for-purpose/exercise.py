"""Chapter 28, the reader's lab: write the log-odds update and the voxel traversal, build two small occupancy maps
of KITTI 00 (ground truth and dead reckoning, 14 scans, 0.8 m voxels) and compare your numbers with the book's.

    python chapters/28-maps-for-purpose/exercise.py              # your functions
    python chapters/28-maps-for-purpose/exercise.py --reference  # slamfoundry's functions; must print "all agree"
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, maps
from slamfoundry import eval as ev

L_OCC, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -2.0, 3.5      # OctoMap's values, as in the chapter


def update(l, hit):
    """eq-logodds: the log-odds of one voxel after one observation. hit is True for a beam endpoint, False for a
    voxel the beam crossed."""
    raise NotImplementedError("eq-logodds: add L_OCC or L_FREE to l, then clamp the sum to [L_MIN, L_MAX]")


def traverse_ray(o, p, v):
    """eq-dda: the voxels (i, j, k) that the segment from o to p passes through, in order, without the voxel of p."""
    raise NotImplementedError(
        "eq-dda: start at floor(o / v). Per axis keep t_max, the ray parameter of the next boundary, and t_delta = v / |d|. "
        "Step on the axis with the smallest t_max until you reach floor(p / v); |end - start| summed over axes is the "
        "number of steps")


REFERENCE = "--reference" in sys.argv
if REFERENCE:
    def update(l, hit):
        return float(np.clip(l + (L_OCC if hit else L_FREE), L_MIN, L_MAX))


def build(S, idx, frames, v=0.8):
    """Same evidence rule as slamfoundry.maps.scan_update: one beam per hit voxel; a voxel hit in a scan is not freed."""
    grid = {}
    for k in idx:
        X = datasets.kitti_velodyne(frames[k])[:, :3].astype(float)
        r = np.linalg.norm(X, axis=1)
        X = X[(r > 3.0) & (r < 50.0)] @ S[k, :3, :3].T + S[k, :3, 3]
        ijk, first = np.unique(np.floor(X / v).astype(np.int64), axis=0, return_index=True)
        hits = set(map(tuple, ijk))
        if REFERENCE:                                     # slamfoundry casts all beams of a scan at once
            free = set(map(tuple, maps.unpack(maps.traverse(S[k, :3, 3], X[first], v))))
        else:
            free = set()
            for p in X[first]:
                free.update(traverse_ray(S[k, :3, 3], p, v))
        for c in hits:
            grid[c] = update(grid.get(c, 0.0), True)
        for c in free - hits:
            grid[c] = update(grid.get(c, 0.0), False)
    return grid


A0, A1 = 2300, 3420                                       # the chapter's stretch
G = datasets.kitti_poses("00")[A0:A1]
Tcv = datasets.kitti_calib("00")["T_cam0_velo"]
D, _ = ev.align(G, maps.perturb_heading(G, 0.001, np.random.default_rng(28)), "se3")
idx = np.arange(0, len(G), 80)
frames = np.arange(A0, A1)
mg = build(maps.sensor_poses(G, Tcv, T_ref=G[0]), idx, frames)
md = build(maps.sensor_poses(D, Tcv, T_ref=G[0]), idx, frames)
og = {c for c, l in mg.items() if l > 0}
od = {c for c, l in md.items() if l > 0}
rows = [
    ("ex_occ_gt", len(og), 1e-3, 0),
    ("ex_free_gt", sum(l < 0 for l in mg.values()), 1e-3, 0),
    ("ex_iou_dr", f"{len(og & od) / len(og | od):.4f}", 0, 2e-3),
]
compare(rows, __file__)
