"""Truncated signed distance maps: posed depth images and LiDAR scans in, distances, gradients and a triangle mesh out.

A voxel stores a distance in metres, positive in free space and negative behind the surface, and a weight. The voxel ijk
is the one of slamfoundry.maps, floor(p / v), and its value belongs to its centre. Voxels are kept in blocks of 8 x 8 x 8,
and only blocks that the truncation band of a measurement touched exist. Poses are T_WC or T_WS, camera x right, y down,
z forward, pixels (u, v) = (column, row) with whole numbers at pixel centres.

What was decided, and why:

- Distance. Every measurement is a plane through the measured point p with a unit direction m that points away from
  the sensor, and voxel centre x gets (p - x) . m. With m the camera's z axis this is depth minus z (Open3D's
  VoxelBlockGrid), with m along the beam it is the distance along the beam (voxblox). Both are projective: on a surface
  tilted by an angle a they are too large by about 1 / cos a. With m the surface normal the value is the distance to the
  tangent plane, right for a plane at any angle, and off by about (d tan a)^2 / 2R at a distance d from a sphere
  of radius R. That is the default for depth images, whose normals come from a local fit. A scan has no order to
  fit in, so it takes normals if you have them (registration.Cloud(P).N) and uses the beam otherwise
- Weight. 1 per measurement, or what you pass, say the inverse variance of the depth. With normals it is multiplied
  by cos^2 a, against the error above, and measurements beyond 80 degrees are left out. A voxel holds the weighted mean
- Truncation. A measurement says nothing about voxels more than `trunc` behind it, and `trunc` is the largest value
  stored. Take at least 3 voxels, so that the surface has neighbours on both sides, and 3 standard deviations of the
  range noise. Two surfaces of a thing thinner than `trunc` disturb each other
- Free space. In the blocks that a measurement touches, voxels in front of the surface get `trunc` at most. Free
  space farther away is not stored, and a surface that has gone stays until something is measured in its blocks
  again; maps.OccupancyMap records free space
- Never seen. Weight 0, and NaN from `query`; no triangle has a corner there

With SLAMFOUNDRY_CUDA=1 the voxels are kept on the GPU from the first image or scan of 2000 measurements on, and come back when somebody
reads them. The results are the same bit for bit. Every reading between two measurements costs a copy of the whole map, 0.6 s for each GB.

Beside the outline of an object, voxels are also seen against what is behind it. They then hold too large a value, as in
every map of this kind.

The method is Curless and Levoy's [@curless1996volumetric] and KinectFusion's [@newcombe2011kinectfusion]. Read, not copied: Open3D
(t/geometry/kernel/VoxelBlockGridImpl.h, MIT), voxblox (tsdf_integrator.cc, BSD) and vdbfusion (VDBVolume.cpp, MIT), which takes the distance
from point to voxel instead. tools/check_tsdf.py compares with Open3D on real recordings.
"""
import functools
from pathlib import Path

import numpy as np

from . import maps
from .. import _native

N = 8                                # voxels along the edge of a block
COS_MIN = 0.17                       # a surface seen at more than 80 degrees from its normal is not used
FIT = 3                              # normals come from windows of 2 FIT + 1 pixels
_GPU_FROM = 2000                     # pixels of an image or points of a scan from which a map moves to the GPU if asked to


def tangent_planes(depth, K):
    """The plane at each pixel of a depth image (H, W), in metres along z: unit normals (H, W, 3) in the camera frame,
    pointing away from the camera, and the cosine of the angle between normal and viewing ray (H, W), 0 where there is no
    plane. The inverse depth of a plane is linear in the pixel, so a line fit in u and v over the measured pixels of the window is
    exact for it. Needs half of the window. Depth that is not positive and finite is not measured."""
    depth = np.asarray(depth, float)
    if kernel := _native.load("tsdf"):
        return kernel.tangent_planes(depth, *_pinhole(K), FIT)
    seen = np.isfinite(depth) & (depth > 0)
    q = np.divide(1.0, depth, out=np.zeros_like(depth), where=seen)
    s = np.arange(-FIT, FIT + 1.0)

    def slide(A, power, axis):                                 # sum over the window of A times offset^power
        P = np.pad(A, [(FIT, FIT) if a == axis else (0, 0) for a in (0, 1)])
        n = A.shape[axis]
        return sum(c * P.take(range(k, k + n), axis) for k, c in enumerate(s ** power) if c)

    def moments(A, powers):                                    # sum of A du^i dv^j for each (i, j)
        along = {i: slide(A, i, 1) for i in {i for i, _ in powers}}
        return [slide(along[i], j, 0) for i, j in powers]

    n, u, w, uu, uw, ww = moments(seen.astype(float), [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)])
    r, ru, rw = moments(q, [(0, 0), (1, 0), (0, 1)])
    ok = seen & (n >= len(s) ** 2 / 2)
    n, u, w, uu, uw, ww, r, ru, rw = (a[ok] for a in (n, u, w, uu, uw, ww, r, ru, rw))
    uu, uw, ww = uu - u * u / n, uw - u * w / n, ww - w * w / n         # the constant eliminated
    ru, rw = ru - u * r / n, rw - w * r / n
    det = uu * ww - uw * uw                                    # > 0: half of a square window is never on one line
    a, b = (ww * ru - uw * rw) / det, (uu * rw - uw * ru) / det
    c = (r - a * u - b * w) / n                                # 1/z = a du + b dv + c around the pixel
    row, col = np.nonzero(ok)
    fx, fy, cx, cy = _pinhole(K)
    normal = np.stack([a * fx, b * fy, c - a * (col - cx) - b * (row - cy)], 1)       # normal . X = 1 on the plane
    size = np.linalg.norm(normal, axis=1)
    m, cos = np.zeros((*depth.shape, 3)), np.zeros(depth.shape)
    m[ok] = normal / size[:, None]
    cos[ok] = c / (size * np.sqrt(((col - cx) / fx) ** 2 + ((row - cy) / fy) ** 2 + 1))
    return m, np.maximum(cos, 0)


def _pinhole(K):
    return K[0, 0], K[1, 1], K[0, 2], K[1, 2]


def _segments(start, end, size):
    """Keys of the cells of this size on the segments from start to end (n, 3), one segment after the other, and the segment of each."""
    cells = [np.floor(p / size).astype(np.int64) for p in (start, end)]
    crossed = np.abs(cells[1] - cells[0]).sum(1)
    ray = [np.flatnonzero(crossed > k) for k in range(crossed.max(initial=0))]         # traverse goes step by step in this order
    ray = np.concatenate([*ray, np.arange(len(end))])
    o = np.argsort(ray, kind="stable")
    return np.concatenate([maps.traverse(start, end, size), maps.pack(cells[1])])[o], ray[o]


def _touched(z, used, T, pinhole, trunc, size):
    """Keys, sorted, of the blocks of this size that the viewing rays pass through within trunc along z of the depth z (H, W)."""
    if kernel := _native.load("tsdf"):
        return kernel.touched(z, used, T, *pinhole, trunc, size)
    fx, fy, cx, cy = pinhole
    row, col = np.nonzero(used)
    x, y, z = (col - cx) / fx, (row - cy) / fy, z[used]
    r = np.stack([x * T[a, 0] + y * T[a, 1] + T[a, 2] for a in range(3)], 1)
    start, end = (T[:3, 3] + r * s[:, None] for s in (np.maximum(z - trunc, 0), z + trunc))
    return np.unique(_segments(start, end, size)[0])


def _fuse(D, G, at, blocks, v, trunc, T, pinhole, z, m, q, weight):
    """Adds the planes m . X = q of the pixels to the voxels of these blocks, which are at `at` in the distances D and weights G."""
    if kernel := _native.load("tsdf"):
        return kernel.fuse(D, G, at, maps.unpack(blocks), v, trunc, T, *pinhole, z, m, q, weight)
    fx, fy, cx, cy = pinhole
    H, W = z.shape
    z, m, q, weight = z.ravel(), m.reshape(-1, 3), q.ravel(), weight.ravel()
    first = maps.unpack(blocks) * N                            # camera coordinates of the centres, one term per axis of the block:
    x, y, zc = (sum(((first[:, a, None] + np.arange(N) + 0.5) * v - T[a, 3]).reshape(-1, *np.roll([N, 1, 1], a)) * T[a, c]
                    for a in range(3)) for c in range(3))
    i = np.flatnonzero(zc > 0)
    x, y, zc = x.ravel()[i], y.ravel()[i], zc.ravel()[i]
    col, row = np.floor(fx * x / zc + cx + 0.5), np.floor(fy * y / zc + cy + 0.5)
    inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    i, x, y, zc = i[inside], x[inside], y[inside], zc[inside]
    p = (row[inside] * W + col[inside]).astype(np.int64)
    d = q[p] - (x * m[p, 0] + y * m[p, 1] + zc * m[p, 2])
    ok = (weight[p] > 0) & (z[p] - zc >= -trunc) & (d >= -trunc)
    i, d, p = i[ok], d[ok], p[ok]
    i = np.unravel_index(at[i // N ** 3] * N ** 3 + i % N ** 3, D.shape)
    D[i], G[i] = _mean(D[i], G[i], np.minimum(d, trunc), weight[p])


def _beams(start, end, P, beam, m, weight, v, trunc):
    """Of the voxels between start and end of the beams: keys, sorted, the weighted mean of their distances to the planes through P with
    direction m, and the sum of the weights."""
    if kernel := _native.load("tsdf"):
        return kernel.beams(start, end, P, beam, m, weight, v, trunc)
    keys, ray = _segments(start, end, v)
    off = P[ray] - maps.centres(keys, v)
    d = (off * m[ray]).sum(1)
    ok = (d >= -trunc) & ((off * beam[ray]).sum(1) >= -trunc)
    keys, back = np.unique(keys[ok], return_inverse=True)
    w = weight[ray[ok]]
    total = np.bincount(back, w, len(keys))
    return keys, np.bincount(back, w * np.minimum(d[ok], trunc), len(keys)) / total, total


def _surface(d, w, where, blocks, v, min_weight):
    """TSDF.mesh. where: the places of these blocks in the distances d and weights w."""
    count, table = _triangles()
    if kernel := _native.load("tsdf"):
        return kernel.surface(d, w, where, blocks, v, min_weight, count, table)
    corner = np.indices((2, 2, 2)).reshape(3, 8).T
    n, ids, value = len(blocks), [], []
    ijk = maps.unpack(blocks)
    near = np.stack([np.searchsorted(blocks, maps.pack(ijk + c)) for c in corner], 1)        # rank of each neighbour
    there = np.append(blocks, -1)[near] == np.stack([maps.pack(ijk + c) for c in corner], 1)
    for s in range(0, n, 4096):                            # blocks at a time, for memory
        rank, has = near[s:s + 4096], there[s:s + 4096]
        P = np.full((len(rank), N + 1, N + 1, N + 1), np.nan, np.float32)      # a block and the first layer of its neighbours
        for c, r, h in zip(corner, rank.T, has.T):
            to = tuple(slice(N, N + 1) if e else slice(0, N) for e in c)
            of = tuple(slice(0, 1) if e else slice(0, N) for e in c)
            at = where[r[h]]
            P[(h, *to)] = np.where(w[(at, *of)] > min_weight, d[(at, *of)], np.nan)
        C = [P[:, x:x + N, y:y + N, z:z + N] for x, y, z in corner]
        code = sum((c < 0).astype(np.uint8) << k for k, c in enumerate(C))
        code[np.isnan(sum(C))] = 0
        cube = np.stack(np.nonzero(count[code]), 1)
        code = code[tuple(cube.T)]
        which = np.repeat(np.arange(len(cube)), count[code])
        step = np.arange(len(which)) - np.repeat(np.cumsum(count[code]) - count[code], count[code])
        edge = table[code[which], step]                    # (triangles, 3, 2): the two corners of each cut edge
        low, axis = cube[which, None, 1:] + corner[edge[..., 0]], corner[edge[..., 0]] ^ corner[edge[..., 1]]
        a, b = (P[(cube[which, 0, None], *np.moveaxis(x, -1, 0))].astype(float) for x in (low, low + axis))
        owner = rank[cube[which, 0, None], (low // N) @ [4, 2, 1]]           # the block of the lower voxel, which exists
        ids.append(((owner * N ** 3 + low % N @ [N * N, N, 1]) * 3 + axis @ [0, 1, 2]).ravel())
        value.append((a / (a - b)).ravel())
    if not sum(map(len, ids)):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    ids, first, F = np.unique(np.concatenate(ids), return_index=True, return_inverse=True)      # one vertex per cut edge
    low, axis = np.divmod(ids, 3)
    V = ijk[low // N ** 3] * N + np.stack(np.unravel_index(low % N ** 3, (N, N, N)), 1) + 0.5
    V[np.arange(len(V)), axis] += np.concatenate(value)[first]
    return V * v, F.reshape(-1, 3)


def _mean(d, w, new_d, new_w):
    """The weighted mean, in double precision; the map stores single."""
    total = w + new_w
    return (d * w.astype(float) + new_d * new_w) / total, total


class TSDF:
    """Sparse map of voxel size v and truncation distance trunc, both in metres."""

    def __init__(self, v, trunc):
        if not 0 < v < trunc < np.inf:
            raise ValueError("the truncation distance has to be larger than a voxel, and both positive")
        self.v, self.trunc = float(v), float(trunc)
        self.blocks = np.empty(0, np.int64)                    # maps.pack(ijk // 8), sorted
        self.at = np.empty(0, np.int64)                        # where each block is in d and w
        self._d = np.zeros((0, N, N, N), np.float32)
        self._w = np.zeros((0, N, N, N), np.float32)
        self._gpu = None                                       # the voxels on the GPU, with SLAMFOUNDRY_CUDA=1
        self._ahead = False                                    # these are newer than _d and _w
        self._fits = True

    @property
    def d(self):
        """Distances, (places, 8, 8, 8). A map on the GPU comes back for this, and goes there again with the next measurement. So change
        what you read before that, and read it again after it."""
        self._leave_gpu()
        return self._d

    @property
    def w(self):
        """Weights, as d."""
        self._leave_gpu()
        return self._w

    def _read(self):
        """d and w for reading only: the voxels stay on the GPU as well."""
        if self._ahead:
            (self._d, self._w), self._ahead = self._gpu.get(len(self.blocks)), False
        return self._d, self._w

    def _leave_gpu(self):
        self._read()
        self._gpu = None

    def __getstate__(self):                                    # to copy or to pickle a map
        self._read()
        return {**self.__dict__, "_gpu": None}

    def _on_gpu(self, n):
        """Whether the GPU adds a measurement of n pixels or points. Moves the voxels to where they are needed."""
        kernel = _native.cuda("tsdf")
        if kernel and self._gpu is None and self._fits and n and n >= _GPU_FROM:
            gpu = kernel.Volume(self.v, self.trunc)
            self._fits = gpu.room(len(self.blocks))
            if self._fits:
                gpu.put(self._d, self._w, len(self.blocks))
                self._gpu = gpu
        on = bool(kernel and self._gpu and n)
        if not on:
            self._leave_gpu()
        return on

    def _places(self, blocks):
        """Where these blocks (keys, sorted, unique) are in d and w. Makes the missing ones. None, and no change: the GPU has no room."""
        i, n = np.searchsorted(self.blocks, blocks), len(self.blocks)
        new = np.append(self.blocks, -1)[i] != blocks
        k = int(new.sum())
        if self._gpu:
            if not self._gpu.room(n + k):
                return None
        elif n + k > len(self.d):
            more = np.zeros((n + k + n // 2 - len(self.d), N, N, N), np.float32)
            self._d, self._w = np.concatenate([self.d, more]), np.concatenate([self.w, more])
        self.blocks, self.at = np.insert(self.blocks, i[new], blocks[new]), np.insert(self.at, i[new], np.arange(n, n + k))
        return self.at[i + np.cumsum(new) - new]

    def _need(self, *points):
        for p in points:
            if len(p) and not np.abs(p).max() < (maps._OFF - N) * self.v:          # NaN too
                raise ValueError("a point is not finite, or a voxel index is not below 2^20: the voxels are too small for this scene")

    def _need_view(self, T, K, size, z_max):
        """Raises unless every voxel that a depth image can reach has an index."""
        T, (fx, fy, cx, cy) = np.asarray(T, float), _pinhole(K)
        x, y = (np.arange(size[1]) - cx) / fx, (np.arange(size[0]) - cy) / fy
        reach = np.max([np.abs(x).max(initial=0), np.abs(y).max(initial=0), 1]) * (z_max + self.trunc)
        self._need(np.abs(T[:3, 3]) + reach * np.abs(T[:3, :3]).sum(1))

    def _add(self, blocks, add):
        """Adds what the GPU holds of a measurement that touches these blocks. False, and no change, where it does not fit: the map then
        goes on without the GPU."""
        at = None if blocks is None else self._places(blocks)
        if at is None:
            self._leave_gpu()
            self._fits = False
            return False
        self._ahead = True
        add(at)
        return True

    def integrate_depth(self, T_WC, K, depth, along="normal", weight=1.0):
        """Adds a depth image (H, W) in metres along z, taken at T_WC (4, 4) with the pinhole matrix K. Pixels that are not
        positive and finite are skipped; set those to 0 that you do not trust. along: "normal" for the distance to the
        surface's tangent plane, "z" for depth minus z. weight: a number, or one per pixel; 0 leaves a pixel out. A voxel
        takes the pixel nearest to where its centre is seen."""
        depth = np.asarray(depth, float)
        if depth.ndim != 2 or along not in ("normal", "z"):
            raise ValueError('a depth image (H, W) is needed, and along is "normal" or "z"')
        if self._on_gpu(depth.size):
            m = self._gpu
            z_max = m.image(depth, weight if np.ndim(weight) == 0 else np.broadcast_to(weight, depth.shape), *_pinhole(K), FIT if along == "normal" else 0, COS_MIN)
            self._need_view(T_WC, K, depth.shape, z_max)
            if self._add(m.image_blocks(T_WC), m.add_image):
                return
        weight = np.where(np.isfinite(depth) & (depth > 0), weight, 0.0)
        z = np.where(weight > 0, depth, 0.0)
        fx, fy, cx, cy = pinhole = _pinhole(K)
        x, y = (np.arange(z.shape[1]) - cx) / fx, ((np.arange(z.shape[0]) - cy) / fy)[:, None]
        if along == "normal":
            m, cos = tangent_planes(z, K)
            weight = weight * np.where(cos > COS_MIN, cos * cos, 0.0)
            q = z * (x * m[..., 0] + y * m[..., 1] + m[..., 2])                   # m . X = q on the plane, in the camera frame
        else:
            m, q = np.broadcast_to([0.0, 0.0, 1.0], (*z.shape, 3)), z
        T, used = np.asarray(T_WC, float), weight > 0
        self._need_view(T, K, z.shape, z.max(initial=0))
        blocks = _touched(z, used, T, pinhole, self.trunc, N * self.v)
        at = self._places(blocks)
        _fuse(self.d, self.w, at, blocks, self.v, self.trunc, T, pinhole, z, m, q, weight)

    def integrate_scan(self, T_WS, points, normals=None, weight=1.0):
        """Adds a scan, points (n, 3) in the sensor frame, taken at T_WS (4, 4). normals (n, 3), unit and of either sign, make
        the distance the one to the tangent plane; without them it is measured along the beam. weight: a number, or one
        per point; 0 leaves a point out. So does a coordinate or a normal that is not finite. A beam changes the voxels it passes
        through within trunc of its end, and those only, so rings that are farther apart than a voxel leave gaps. Take the voxels
        accordingly."""
        P = np.asarray(points, float)
        if P.ndim != 2 or P.shape[1] != 3 or normals is not None and np.shape(normals) != P.shape:
            raise ValueError("points (n, 3) are needed, and as many normals")
        reach = np.linalg.norm(P, axis=1)[:, None]
        used = np.isfinite(reach[:, 0]) & (reach[:, 0] > 0)
        P, reach, weight = (np.compress(used, a, 0) for a in (P, reach, np.broadcast_to(weight, len(P)).astype(float)))      # faster than P[used]
        m = beam = P / reach
        if normals is not None:
            normals = np.compress(used, np.asarray(normals, float), 0)
            cos = (beam * normals).sum(1)
            m = normals * np.sign(cos)[:, None]
            weight = weight * np.where(np.abs(cos) > COS_MIN, cos * cos, 0.0)
        used = weight > 0
        R, t = T_WS[:3, :3], T_WS[:3, 3]
        P, reach, weight = (np.compress(used, a, 0) for a in (P, reach, weight))
        P, beam, m = P @ R.T + t, *(None if a is None else np.compress(used, a, 0) @ R.T for a in (beam, None if normals is None else m))
        if self._on_gpu(len(P)):
            self._need(*self._gpu.scan(P, beam, m, reach, weight, t))
            if self._add(self._gpu.scan_blocks(), self._gpu.add_scan):
                return
        start, end = t + beam * np.maximum(reach - self.trunc, 0), P + beam * self.trunc
        self._need(start, end)
        keys, d, total = _beams(start, end, P, beam, beam if m is None else m, weight, self.v, self.trunc)
        ijk = maps.unpack(keys)
        blocks, back = np.unique(maps.pack(ijk // N), return_inverse=True)
        i = (self._places(blocks)[back], *(ijk % N).T)
        self.d[i], self.w[i] = _mean(self.d[i], self.w[i], d, total)

    def voxels(self):
        """The voxels seen: keys as in maps (sorted; maps.centres gives the points), distances and weights."""
        d, w = self._read()
        i = np.flatnonzero(w[self.at] > 0)
        block, i = i // N ** 3, i % N ** 3
        first, inside = maps.pack(maps.unpack(self.blocks) * N), maps.pack(np.indices((N, N, N)).reshape(3, -1).T) - maps.pack([[0, 0, 0]])
        keys, i = first[block] + inside[i], self.at[block] * N ** 3 + i
        o = np.argsort(keys)
        i = i[o]
        return keys[o], d.ravel()[i], w.ravel()[i]

    def _values(self, ijk):
        """Distances of voxels (..., 3), NaN where never seen."""
        ijk, (d, w) = np.asarray(ijk), self._read()
        far = (np.abs(ijk) >= maps._OFF).any(-1)
        blocks = maps.pack(np.where(far[..., None], 0, ijk).reshape(-1, 3) // N).reshape(far.shape)
        i = np.searchsorted(self.blocks, blocks)
        known = (np.append(self.blocks, -1)[i] == blocks) & ~far
        i = (np.append(self.at, 0)[np.where(known, i, 0)], *np.moveaxis(ijk % N, -1, 0))
        if not len(self.blocks):
            return np.full(far.shape, np.nan)
        return np.where(known & (w[i] > 0), d[i].astype(float), np.nan)

    def query(self, points):
        """Signed distance (n,) in metres at points (n, 3) in the world frame, and its gradient (n, 3), which points into free
        space and has length 1 where the distance is one. Between voxel centres both come from trilinear interpolation. NaN
        unless all eight centres around the point have been seen."""
        g = np.asarray(points, float).reshape(-1, 3) / self.v - 0.5
        ok = (np.abs(g) < maps._OFF).all(1)                    # false for NaN
        g = np.where(ok[:, None], g, 0.0)
        low = np.floor(g).astype(np.int64)
        f = g - low
        corner = np.indices((2, 2, 2)).reshape(3, 8).T
        D = np.where(ok[:, None], self._values(low[:, None] + corner), np.nan)
        part = np.where(corner, f[:, None], 1 - f[:, None])    # (n, 8, 3): the weight of a corner is the product of three
        slope = np.where(corner, 1.0, -1.0) / self.v
        x, y, z = np.moveaxis(part, 2, 0)
        grad = np.stack([slope[:, 0] * y * z, x * slope[:, 1] * z, x * y * slope[:, 2]], 2)
        return (D * x * y * z).sum(1), (D[:, :, None] * grad).sum(1)

    def mesh(self, min_weight=0.0):
        """The surface as vertices (n, 3) in the world frame and triangles (m, 3), indices counter-clockwise seen from free
        space. Marching cubes between the centres of voxels whose weight is above min_weight; a cube with another corner
        gives nothing, so the mesh ends where the map does. Everywhere else each edge belongs to two triangles."""
        return _surface(*self._read(), self.at, self.blocks, self.v, min_weight)


def build(poses, scans, v, trunc, min_range=0.0, max_range=np.inf):
    """TSDF from sensor poses T_WS (N, 4, 4) and scans in the sensor frame (an array (n, 3) for each pose, or anything that yields them
    in turn): integrate_scan of the points within the range. After loops have moved the poses, build the map again from the corrected
    ones, tsdf.build(slam.trajectory(), scans, v, trunc): a map that was fused with the old poses cannot be bent afterwards."""
    vol = TSDF(v, trunc)
    for T, P in zip(poses, scans, strict=True):
        P = np.asarray(P, float)
        r = np.linalg.norm(P, axis=1)
        vol.integrate_scan(T, P[(r > min_range) & (r < max_range)])
    return vol


@functools.cache
def _triangles():
    """The table of marching cubes: triangles per case (256,), and their corners (256, 5, 3, 2), each the edge from voxel to voxel
    that the surface cuts. Bit k of a case: corner k, at (k >> 2, k >> 1 & 1, k & 1), is behind the surface.

    Made here, not typed in. On each face of the cube the surface cuts off every run of corners behind it on its own. That depends on the face
    alone, so the two cubes at a face agree and the mesh has no cracks, which the table of Lorensen and Cline (1987) does not promise.
    The cuts join into closed loops of 3 to 7 edges, and each loop is split from a corner that puts no new edge into a face, where the next cube
    could have the same one."""
    faces = []
    for a, b, c in ((4, 2, 1), (2, 1, 4), (1, 4, 2)):          # the bits of an axis and of the two after it
        ring = [0, b, b | c, c]                                # counter-clockwise from the positive side
        faces += [[k | a for k in ring], ring[::-1]]
    edge = lambda p, q: (min(p, q), max(p, q))
    on = [{edge(f[i - 1], f[i]) for i in range(4)} for f in faces]
    count, table = np.zeros(256, np.int64), np.zeros((256, 5, 3, 2), np.int64)
    for case in range(256):
        follow = {}                                            # cut edge -> the next one of its loop
        for f in faces:
            behind = [case >> k & 1 for k in f]
            for i in range(4):
                if behind[i] and not behind[i - 1]:
                    j = next(j for j in range(i, i + 4) if not behind[(j + 1) % 4])
                    follow[edge(f[i - 1], f[i])] = edge(f[j % 4], f[(j + 1) % 4])
        out = []
        while follow:
            loop = [min(follow)]
            while (e := follow.pop(loop[-1])) != loop[0]:
                loop.append(e)
            n = len(loop)
            turned = (loop[s:] + loop[:s] for s in range(n))
            loop = next(p for p in turned if not any(p[0] in f and q in f for q in p[2:n - 1] for f in on))
            out += [(loop[0], loop[i], loop[i + 1]) for i in range(1, n - 1)]
        count[case] = len(out)
        table[case, :len(out)] = np.array(out, np.int64).reshape(-1, 3, 2)
    return count, table


def save_ply(path, vertices, triangles):
    """Writes a mesh as binary PLY: x, y, z as 32-bit floats and triangles as 32-bit indices, in the order given."""
    V, F = np.asarray(vertices, "<f4"), np.asarray(triangles)
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3 or F.size and not 0 <= F.min() <= F.max() < len(V):
        raise ValueError("vertices (n, 3) and triangles (m, 3) with indices below n are needed")
    faces = np.empty(len(F), [("n", "u1"), ("corners", "<i4", 3)])
    faces["n"], faces["corners"] = 3, F
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    Path(path).write_bytes(header.encode() + V.tobytes() + faces.tobytes())
