"""Voxel occupancy maps and map comparison (chapter 28).

A voxel is addressed by its integer index ijk = floor(p / v) for a point p and voxel size v, the same rule as Open3D's
VoxelGrid with a grid-aligned origin. Indices are packed into one int64 key (21 bits per axis), so a map is two sorted
arrays: keys and log-odds values. Voxels never observed are not stored; they are unknown.

The update follows OctoMap [@hornung2013octomap]: a beam endpoint adds L_OCC to its voxel, every voxel the beam
crosses adds L_FREE, the result is clamped to [L_MIN, L_MAX], and within one scan a voxel hit by any beam is not
also updated as free.
"""
import numpy as np

from .. import _native
from ..core.pose import inv_T

# OctoMap's values (Hornung et al. 2013, pdf p. 10): p = 0.7 for a hit, 0.4 for a miss, clamped to [0.12, 0.97]
L_OCC, L_FREE = 0.85, -0.4
L_MIN, L_MAX = -2.0, 3.5

_OFF, _BITS = 1 << 20, 21
_BOX = 1 << 28            # voxels in the largest box that a scan is marked in, one byte each
_GPU_FROM = 5000          # points in the first scan, per metre of voxel size, from which build runs on the GPU if asked to


def pack(ijk):
    """(N, 3) integer voxel indices to int64 keys. An index needs 21 bits: one outside [-2^20, 2^20) would share the key of another voxel, so it
    raises ValueError, as the kernels do. NaN and infinite indices are among them."""
    ijk = np.asarray(ijk, np.int64) + _OFF
    if np.bitwise_or.reduce(ijk, axis=None) >> _BITS:
        raise ValueError("a voxel index is not below 2^20: the voxels are too small for this scene")
    return (ijk[:, 0] << 2 * _BITS) | (ijk[:, 1] << _BITS) | ijk[:, 2]


def unpack(keys):
    m = (1 << _BITS) - 1
    keys = np.asarray(keys, np.int64)
    return np.stack([(keys >> 2 * _BITS) & m, (keys >> _BITS) & m, keys & m], 1) - _OFF


def voxel_keys(points, v):
    return pack(np.floor(np.asarray(points) / v))


def centres(keys, v):
    return (unpack(keys) + 0.5) * v


def traverse(origin, ends, v):
    """Keys of every voxel that the segments from origin to each end pass through, the end voxel excluded
    (eq-dda, Amanatides and Woo's traversal). Keys repeat across rays. All rays advance together: one numpy step
    per voxel boundary crossed, so the loop runs as many times as the longest ray has crossings."""
    o = np.asarray(origin, float) / v                          # work in voxel units
    p = np.asarray(ends, float).reshape(-1, 3) / v
    c0 = np.floor(o).astype(np.int64)
    e = np.floor(p).astype(np.int64)
    d = p - o
    step = np.sign(d).astype(np.int64)
    n = np.abs(e - c0).sum(1)                                  # each crossing changes one index by one
    with np.errstate(divide="ignore", invalid="ignore"):
        t_max = np.where(d != 0, (c0 + (step > 0) - o) / d, np.inf)   # ray parameter of the first boundary per axis
        t_delta = np.where(d != 0, 1.0 / np.abs(d), np.inf)           # parameter between boundaries per axis
    live = n > 0
    cur = np.broadcast_to(c0, e.shape)[live].copy()
    e, step, t_max, t_delta, n = e[live], step[live], t_max[live], t_delta[live], n[live]
    out, k = [], 0
    while len(n):
        out.append(pack(cur))
        tm = np.where(cur == e, np.inf, t_max)  # never step past the end voxel
        ax = np.argmin(tm, 1)
        r = np.arange(len(ax))
        cur[r, ax] += step[r, ax]
        t_max[r, ax] += t_delta[r, ax]
        k += 1
        keep = n > k
        if not keep.all():
            cur, e, step, t_max, t_delta, n = cur[keep], e[keep], step[keep], t_max[keep], t_delta[keep], n[keep]
    return np.concatenate(out) if out else np.empty(0, np.int64)


def _walk(origin, ends, v, lo, w):
    """traverse, several times faster: yields the voxels step by step as the integers (ijk - lo) @ w. The longest rays come
    first, so the rays still under way are a prefix of every array, and nothing is masked or copied. The yielded array is
    reused: read it before the next step."""
    o = np.asarray(origin, float) / v                          # work in voxel units
    p = np.asarray(ends, float).reshape(-1, 3) / v
    c0 = np.floor(o).astype(np.int64)
    left = np.floor(p).astype(np.int64) - c0                   # boundaries still to cross per axis, with sign
    n = np.abs(left).sum(1)                                    # each crossing changes one index by one
    order = np.argsort(-n, kind="stable")
    n, left, d = n[order], left[order], (p - o)[order]
    step = np.sign(d).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_max = np.where(left != 0, (c0 + (step > 0) - o) / d, np.inf).ravel()    # ray parameter of the first boundary
        t_delta = np.where(d != 0, 1.0 / np.abs(d), np.inf).ravel()       # and between boundaries, per axis
    cur, jump = np.full(len(n), (c0 - lo) @ w), (step * w).ravel()
    left, row = np.abs(left).ravel(), np.arange(0, 3 * len(n), 3)
    for m in np.searchsorted(-n, -np.arange(n.max(initial=0))):           # the number of rays with more than k crossings
        yield cur[:m]
        x, y, z = t_max[:3 * m].reshape(-1, 3).T
        i = row[:m] + np.where(x <= y, np.where(x <= z, 0, 2), np.where(y <= z, 1, 2))      # the next boundary's axis
        cur[:m] += jump[i]
        left[i] = to_go = left[i] - 1
        t_max[i] = np.where(to_go == 0, np.inf, t_max[i] + t_delta[i])      # never past the end voxel


def scan_update(origin, points, v):
    """One scan's evidence: (hit keys, free keys), each unique, disjoint. One beam is cast per hit voxel, to the first
    point that fell in it; a voxel hit in this scan is not also marked free (OctoMap, pdf p. 10)."""
    points = np.asarray(points)
    kernel = _native.load("maps") if points.dtype == np.float64 else None
    out = kernel and kernel.scan_update(origin, points, v)
    if out:
        return out
    keys, first = np.unique(voxel_keys(points, v), return_index=True)
    ijk = np.vstack([unpack(keys), np.floor(np.asarray(origin, float)[None] / v).astype(np.int64)])
    lo = ijk.min(0) - 1                                        # one voxel of margin: float32 points are rounded to
    shape = ijk.max(0) - lo + 2                                # their voxel in float32, and followed in float64
    if np.prod(shape, dtype=float) > _BOX:
        free = np.unique(traverse(origin, points[first], v))
        return keys, np.setdiff1d(free, keys, assume_unique=True)
    crossed = np.zeros(shape, bool)
    for cur in _walk(origin, points[first], v, lo, np.array([shape[1] * shape[2], shape[2], 1])):
        crossed.ravel()[cur] = True
    crossed[tuple((ijk[:-1] - lo).T)] = False
    return keys, pack(np.argwhere(crossed) + lo)


class OccupancyMap:
    """Sparse voxel map: sorted int64 keys and float32 log-odds. Unknown voxels are absent (log-odds 0, p = 0.5)."""

    def __init__(self, v):
        self.v = v
        self.keys = np.empty(0, np.int64)
        self.l = np.empty(0, np.float32)

    def integrate(self, hit, free):
        """eq-logodds: l <- clamp(l + L_OCC) for hit voxels, clamp(l + L_FREE) for crossed voxels."""
        keys = np.concatenate([hit, free])
        dl = np.concatenate([np.full(len(hit), L_OCC), np.full(len(free), L_FREE)]).astype(np.float32)
        o = np.argsort(keys)
        keys, dl = keys[o], dl[o]
        i = np.searchsorted(self.keys, keys)
        old = i < len(self.keys)
        old[old] = self.keys[i[old]] == keys[old]
        prev = np.zeros(len(keys), np.float32)
        prev[old] = self.l[i[old]]
        new_l = np.clip(prev + dl, L_MIN, L_MAX)
        self.l[i[old]] = new_l[old]
        self.keys = np.insert(self.keys, i[~old], keys[~old])
        self.l = np.insert(self.l, i[~old], new_l[~old])

    def occupied(self):
        return self.keys[self.l > 0]

    def free(self):
        return self.keys[self.l < 0]

    def state(self, keys):
        """+1 occupied, -1 free, 0 unknown, for each key."""
        i = np.clip(np.searchsorted(self.keys, keys), 0, max(len(self.keys) - 1, 0))
        found = (len(self.keys) > 0) & (self.keys[i] == keys)
        return np.where(found, np.sign(self.l[i]), 0).astype(int)


class _Rows:
    """OccupancyMap while it is built: integrate gives the same log-odds bit for bit, without a sort and without moving the
    whole map to insert a voxel. Voxels are stored in rows of 16 along the last axis, those whose keys differ in the last 4
    bits only. A new row goes to the end; only the short sorted list of rows is inserted into. NaN: never seen."""

    def __init__(self):
        self.ids, self.at = np.empty(0, np.int64), np.empty(0, np.int64)       # key >> 4 of each row, sorted, and its place
        self.l = np.empty(0, np.float32)

    def _places(self, keys):
        """Where in l the voxels of these sorted keys are. Makes the rows that are missing."""
        if len(keys) and keys[0] < 0:
            raise ValueError("a voxel index is not below 2^20: the voxels are too small for this scene")
        ids = keys >> 4
        first = np.flatnonzero(np.diff(ids, prepend=-1))
        ids, n = ids[first], len(self.ids)
        i = np.searchsorted(self.ids, ids)
        new = np.append(self.ids, -1)[i] != ids
        if new.any():
            k = int(new.sum())
            self.ids, self.at = np.insert(self.ids, i[new], ids[new]), np.insert(self.at, i[new], np.arange(n, n + k))
            if 16 * (n + k) > len(self.l):
                more = np.full(16 * (n + k) + len(self.l) // 2, np.nan, np.float32)
                more[:len(self.l)] = self.l
                self.l = more
            i += np.cumsum(new) - new
        return np.repeat(16 * self.at[i], np.diff(first, append=len(keys))) + (keys & 15)

    def integrate(self, hit, free):
        for keys, dl in ((hit, np.float32(L_OCC)), (free, np.float32(L_FREE))):
            i = self._places(keys)
            old = self.l[i]
            self.l[i] = np.clip(np.where(np.isnan(old), np.float32(0), old) + dl, L_MIN, L_MAX)

    def put(self, keys, l):
        i = self._places(keys)                                 # first: it may replace self.l
        self.l[i] = l

    def arrays(self):
        l = self.l[:16 * len(self.ids)].reshape(-1, 16)[self.at].ravel()
        i = np.flatnonzero(~np.isnan(l))
        return (self.ids[i >> 4] << 4) | (i & 15), l[i]


def _in_map(T, X, min_range, max_range):
    """The points of a scan within the range, in the map frame."""
    x, y, z = (X if np.issubdtype(X.dtype, np.inexact) else X.astype(float)).T
    r = x * x                                                  # np.linalg.norm, without its temporary arrays
    r += y * y
    r += z * z
    r = np.sqrt(r, out=r)
    P = X.take(np.flatnonzero((r > min_range) & (r < max_range)), 0) @ T[:3, :3].T
    P += T[:3, 3]
    return P


def build(poses, scans, v, min_range=0.0, max_range=np.inf):
    """Occupancy map from sensor poses T_MS (N, 4, 4) and scans in the sensor frame (list of (n, 3)): for each scan,
    OccupancyMap.integrate(*scan_update(...)) of its points within the range."""
    kernel, cuda, odds = _native.load("maps"), _native.cuda("maps"), (L_OCC, L_FREE, L_MIN, L_MAX)
    m = OccupancyMap(v)
    rows = None
    for T, X in zip(poses, scans, strict=True):
        o, P = T[:3, 3], _in_map(T, X, min_range, max_range)
        compiled = P.dtype == np.float64
        if rows is None:
            cuda = cuda if len(P) >= _GPU_FROM * v else None
            rows = (cuda or kernel).Tiles(v, *odds) if cuda or kernel else _Rows()
        if cuda:
            if compiled and rows.add(o, P):
                continue
            so_far, cuda = rows.arrays(), None                 # this scan or the map does not fit on the GPU: go on without it
            rows = kernel.Tiles(v, *odds) if kernel else _Rows()
            rows.put(*so_far)
        if not (kernel and compiled and rows.add(o, P)):
            rows.integrate(*scan_update(o, P, v))
    if rows is not None:
        m.keys, m.l = rows.arrays()
    return m


# ---------- comparing maps ----------

def iou(a, b):
    """Intersection over union of two key sets."""
    a, b = np.unique(a), np.unique(b)
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def chamfer(A, B):
    """Mean of the two one-sided mean nearest-neighbour distances between point sets A and B, the average of
    accuracy and completeness. Returns (chamfer, A->B mean, B->A mean)."""
    from scipy.spatial import cKDTree
    kernel = _native.load("tree") if np.shape(A)[1:] == np.shape(B)[1:] == (3,) else None
    ab, ba = ((kernel.Tree(Y).query(X, 1, np.inf) if kernel else cKDTree(Y).query(X))[0].mean() for X, Y in ((A, B), (B, A)))
    return 0.5 * (ab + ba), ab, ba


# ---------- memory ----------

def octree_nodes(keys, l, depth=16):
    """Inner and leaf node counts of an OctoMap-style octree holding these voxels, after pruning every node whose
    eight children are leaves with equal log-odds (a clamped free or occupied block). Unknown space has no nodes.
    Memory is then n_inner * 80 B + n_leaf * 16 B on a 64-bit machine (Hornung et al. 2013, eq. 8 and pdf p. 8)."""
    ijk = unpack(keys) + (1 << (depth - 1))                    # OctoMap's keys are offset to be non-negative
    val = np.asarray(l, float)
    n_inner = n_leaf = 0
    for _ in range(depth):
        par = pack(ijk >> 1)
        order = np.argsort(par, kind="stable")
        par, val, ijk = par[order], val[order], ijk[order]
        u, start, cnt = np.unique(par, return_index=True, return_counts=True)
        inner = np.add.reduceat(np.isnan(val).astype(int), start)
        vmin = np.minimum.reduceat(np.nan_to_num(val, nan=np.inf), start)
        vmax = np.maximum.reduceat(np.nan_to_num(val, nan=-np.inf), start)
        prune = (cnt == 8) & (inner == 0) & (vmin == vmax)
        n_leaf += int(cnt[~prune].sum() - np.isnan(val).sum())    # children of kept parents that are leaves
        n_inner += int(np.isnan(val).sum())                        # inner nodes made at the previous level
        ijk = unpack(u)
        val = np.where(prune, vmin, np.nan)                        # pruned parent: a leaf; kept parent: inner (nan)
    n_inner += int(np.isnan(val).sum())
    n_leaf += int((~np.isnan(val)).sum())
    return n_inner, n_leaf


# ---------- trajectories for the lab ----------

def sensor_poses(T_cam, T_cam_velo, T_ref=None):
    """KITTI camera poses T_0i (N, 4, 4) to Velodyne poses in the map frame M, the Velodyne frame of T_ref
    (default: the first pose): T_MV = (T_ref T_cv)^-1 T_0i T_cv. M has z up because the Velodyne does."""
    T_ref = T_cam[0] if T_ref is None else T_ref
    return inv_T(T_ref @ T_cam_velo) @ T_cam @ T_cam_velo


def perturb_heading(T, sigma, rng):
    """Dead reckoning as in chapter 00: chain the true relative motions, each with a heading error drawn from
    N(0, sigma^2) radians about the KITTI camera y axis (vertical). Starts at T[0]."""
    from ..core.pose import rotvec_to_R
    dT = inv_T(T[:-1]) @ T[1:]
    out = T.copy()
    for k in range(len(dT)):
        step = dT[k].copy()
        step[:3, :3] = rotvec_to_R([0.0, rng.normal(0, sigma), 0.0]) @ step[:3, :3]
        out[k + 1] = out[k] @ step
    return out
