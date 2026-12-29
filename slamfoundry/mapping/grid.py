"""2D LiDAR SLAM pieces (chapter 25): horizontal scans cut from a spinning 3D LiDAR, a dense log-odds occupancy grid,
and correlative scan matching [@olson2009correlative] with a two-level search whose coarse level is a true upper bound.

A 2D pose is (x, y, theta). se2(x, y, theta) maps scan coordinates into the map: p_M = R(theta) p_S + (x, y).
Grid cell (i, j) covers [x0 + i r, x0 + (i + 1) r) x [y0 + j r, y0 + (j + 1) r); its index is floor((p - origin) / r).
The occupancy update reuses chapter 28's beam traversal (maps.scan_update) in the plane z = 0, and its constants.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage
from .. import _native
from . import maps
from ..core.types import one_of

# ---------- 2D scans from a spinning LiDAR ----------


def ring_index(X, min_gap=500):
    """Ring of every point of a KITTI Velodyne scan. The file stores one laser after another; each laser's revolution
    starts near azimuth 0 (straight ahead) and turns counter-clockwise, so the azimuth wraps from +180 to -180 deg in the
    middle of every ring. Unwrap the azimuth, then a ring is one full turn from the first point. A wrap counts only if
    it comes min_gap points after the previous one (jitter at +-180 deg can fall twice in a row)."""
    az = np.arctan2(X[:, 1], X[:, 0])
    cand = np.nonzero(np.diff(az) < -np.pi)[0] + 1
    starts, last = [], -min_gap
    for c in cand:
        if c - last >= min_gap:
            starts.append(c)
            last = c
    wrap = np.zeros(len(X))
    wrap[starts] = 2 * np.pi
    u = az + np.cumsum(wrap)
    return np.floor((u - u[0]) / (2 * np.pi)).astype(int)


def ring_elevations(X, ring, r_far=20.0):
    """Elevation of each ring in degrees: the median over its returns beyond r_far, where the few-centimetre vertical
    offset of each laser no longer shifts the apparent angle; all returns when fewer than 50 are that far."""
    r = np.hypot(X[:, 0], X[:, 1])
    el = np.degrees(np.arctan2(X[:, 2], r))
    out = np.full(ring.max() + 1, np.nan)
    for k in range(len(out)):
        m = ring == k
        far = m & (r > r_far)
        out[k] = np.median(el[far] if far.sum() >= 50 else el[m])
    return out


def scan_2d(X, el_band=(-0.75, 0.75), r_band=(3.0, 80.0)):
    """A 2D scan: the returns of the rings whose elevation lies in el_band (deg), within r_band (m) of the sensor in
    the horizontal plane, projected onto the sensor's x-y plane. Returns (n, 2) points and the rings used."""
    X = np.asarray(X, float)[:, :3]
    ring = ring_index(X)
    el = ring_elevations(X, ring)
    use = np.nonzero((el >= el_band[0]) & (el <= el_band[1]))[0]
    r = np.hypot(X[:, 0], X[:, 1])
    m = np.isin(ring, use) & (r > r_band[0]) & (r < r_band[1])
    return X[m, :2].copy(), use


def thin(P, cell, rule="centroid"):
    """One point per occupied cell of size `cell`, to bound the cost of matching: the centroid of the cell's points,
    which does not depend on the order of the points. rule="first" keeps the first point met instead; on KITTI, whose
    rings sweep counter-clockwise, that is always the clockwise-most point of the cell, and it biases the heading
    (chapter 25 measures by how much)."""
    one_of("rule", rule, ("centroid", "first"))
    _, i, inv = np.unique(np.floor(P / cell).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    if rule == "first":
        return P[np.sort(i)]
    out = np.zeros((len(i), 2))
    np.add.at(out, inv.ravel(), P)
    return out / np.bincount(inv.ravel())[:, None]


# ---------- 2D poses ----------


def se2(x, y, th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def se2_params(T):
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


def to_2d(T4):
    """(N, 4, 4) poses in a frame with z up to (N, 3) planar poses (x, y, yaw): the projection used as the 2D truth."""
    T4 = np.asarray(T4)
    return np.stack([T4[:, 0, 3], T4[:, 1, 3], np.arctan2(T4[:, 1, 0], T4[:, 0, 0])], 1)


def to_4x4(xyt):
    """(N, 3) planar poses to (N, 4, 4) with z = 0, so chapter 02's scoring functions apply unchanged."""
    xyt = np.atleast_2d(xyt)
    T = np.tile(np.eye(4), (len(xyt), 1, 1))
    c, s = np.cos(xyt[:, 2]), np.sin(xyt[:, 2])
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
    T[:, :2, 3] = xyt[:, :2]
    return T


def transform(xyt, P):
    c, s = np.cos(xyt[2]), np.sin(xyt[2])
    return P @ np.array([[c, s], [-s, c]]) + xyt[:2]


def compose(a, b):
    """a (+) b for planar poses: se2(a) @ se2(b)."""
    return se2_params(se2(*a) @ se2(*b))


def between(a, b):
    """a^-1 (+) b: pose b seen from pose a."""
    return se2_params(np.linalg.inv(se2(*a)) @ se2(*b))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ---------- log-odds occupancy ----------


def logodds(p):
    return np.log(p / (1 - p))


def prob(l):
    """eq-recover: the inverse of the log-odds, p = 1 - 1 / (1 + exp(l)) = 1 / (1 + exp(-l))."""
    return 1.0 / (1.0 + np.exp(-np.asarray(l, float)))


class Grid:
    """Dense log-odds grid over a fixed box, cell size res (m). l = 0 is unknown (p = 0.5)."""

    def __init__(self, xmin, ymin, xmax, ymax, res, l_occ=maps.L_OCC, l_free=maps.L_FREE,
                 l_min=maps.L_MIN, l_max=maps.L_MAX):
        self.res = res
        self.k0 = np.floor(np.array([xmin, ymin]) / res).astype(np.int64)      # global index of cell (0, 0)
        self.origin = self.k0 * res
        n = np.floor(np.array([xmax, ymax]) / res).astype(np.int64) - self.k0 + 1
        self.l = np.zeros(tuple(n), np.float32)
        self.l_occ, self.l_free, self.l_min, self.l_max = l_occ, l_free, l_min, l_max

    def cells(self, pose, P):
        """(hit, free) cell indices (each (k, 2)) of one scan P (n, 2) taken from pose (x, y, theta): the beam
        traversal and the one-update-per-cell rule of chapter 28, in the plane z = 0. Cells off the grid are dropped."""
        Q = transform(pose, P)
        o = np.r_[pose[:2], 0.0]
        hit, free = maps.scan_update(o, np.c_[Q, np.zeros(len(Q))], self.res)
        out = []
        for keys in (hit, free):
            ij = maps.unpack(keys)[:, :2] - self.k0
            ok = (ij >= 0).all(1) & (ij < self.l.shape).all(1)
            out.append(ij[ok])
        return out

    def integrate(self, pose, P):
        """eq-logodds-2d with the inverse sensor model eq-ism: l <- clamp(l + l_occ) where a beam ended,
        clamp(l + l_free) where it passed. Each cell appears once per scan, so plain indexing is enough."""
        hit, free = self.cells(pose, P)
        self.l[hit[:, 0], hit[:, 1]] = np.clip(self.l[hit[:, 0], hit[:, 1]] + self.l_occ, self.l_min, self.l_max)
        self.l[free[:, 0], free[:, 1]] = np.clip(self.l[free[:, 0], free[:, 1]] + self.l_free, self.l_min, self.l_max)

    def occupied_keys(self):
        """Packed keys (chapter 28's maps.pack, z = 0) of the cells that read occupied, for maps.iou."""
        ij = np.argwhere(self.l > 0) + self.k0
        return maps.pack(np.c_[ij, np.zeros(len(ij), np.int64)])

    def occupied_xy(self):
        return (np.argwhere(self.l > 0) + 0.5) * self.res + self.origin

    def save(self, path):
        """The map as ROS's map server reads it: path (.yaml) and an image of the same name (.pgm), black occupied (l > 0), nearly white
        free (l < 0), grey unknown. The rows of the image run from the largest y down. How sure a cell is does not survive."""
        path = Path(path)
        if path.suffix != ".yaml":
            raise ValueError(f"{path}: the name of the .yaml file is needed, the image takes its name")
        v = np.select([self.l > 0, self.l < 0], [0, 254], 205).astype(np.uint8).T[::-1]
        path.with_suffix(".pgm").write_bytes(b"P5\n%d %d\n255\n" % (v.shape[1], v.shape[0]) + v.tobytes())
        path.write_text(f"image: {path.stem}.pgm\nmode: trinary\nresolution: {float(self.res)!r}\n"
                        f"origin: [{float(self.origin[0])!r}, {float(self.origin[1])!r}, 0.0]\n"
                        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")     # 205 reads as (255 - 205) / 255 = 0.1961: unknown


def build(poses, scans, box, res, **kw):
    """Grid from planar poses (N, 3) and scans (list of (n, 2) in the scan frame)."""
    g = Grid(*box, res, **kw)
    for x, P in zip(poses, scans):
        g.integrate(x, P)
    return g


# ---------- correlative scan matching ----------


def _frame(box, res, pad):
    """Origin and size (cells) of a table over a box, with `pad` cells around it."""
    origin = np.floor(np.array(box[:2]) / res) * res - pad * res
    return origin, np.floor((np.array(box[2:]) - origin) / res).astype(int) + pad + 1


def _stamp(r, res, sigma, d_max):
    """eq-table around one reference point: the values of the (2r + 1)^2 cells, the point in the middle, and the floor."""
    g = np.arange(-r, r + 1)
    d, floor = np.sqrt((g[:, None] ** 2 + g ** 2).astype(float)) * res, -d_max ** 2 / (2 * sigma ** 2)
    return np.maximum(-d ** 2 / (2 * sigma ** 2), floor).astype(np.float32), floor


class Table:
    """Olson's rasterised lookup table: the log-likelihood of a return at each cell, -min(d, d_max)^2 / (2 sigma^2)
    for d the distance to the nearest reference point (eq-table). Cells within `pad` of the edge stay at the floor, so
    indices clipped to the table read the floor."""

    def __init__(self, ref, res, sigma, d_max, box, pad=2):
        self.res, self.sigma, self.d_max = res, sigma, d_max
        self.origin, n = _frame(box, res, pad)
        ij = np.floor((ref - self.origin) / res).astype(int)
        ij = ij[(ij >= pad).all(1) & (ij < n - pad).all(1)]
        r = max(int(np.ceil(d_max / res)), 1)                  # no point changes a cell further away than this
        if (2 * r + 1) ** 2 * len(ij) >= np.prod(n):
            hit = np.zeros(tuple(n), bool)
            hit[ij[:, 0], ij[:, 1]] = True
            d = ndimage.distance_transform_edt(~hit) * res
            self.floor = -d_max ** 2 / (2 * sigma ** 2)
            self.L = np.maximum(-d ** 2 / (2 * sigma ** 2), self.floor).astype(np.float32)
        else:                                                  # the same, thirty times faster when the points are few:
            V, self.floor = _stamp(r, res, sigma, d_max)       # stamp the values around every point, the nearest last
            L = np.full(tuple(n + 2 * r), self.floor, np.float32)
            at, o = (ij + r) @ [L.shape[1], 1], np.argsort(V, axis=None)
            L.ravel()[at + ((o // len(V) - r) * L.shape[1] + o % len(V) - r)[:, None]] = V.ravel()[o][:, None]
            self.L = L[r:-r, r:-r].copy()
        self.L[:pad], self.L[-pad:], self.L[:, :pad], self.L[:, -pad:] = self.floor, self.floor, self.floor, self.floor

    def index(self, Q):
        return np.floor((Q - self.origin) / self.res).astype(np.int64)


def bound_table(L, f, aligned=False):
    """eq-bound: the coarse table for blocks of f x f translations. M[c] = max of L over the f x f box of cells that
    starts at c (Hess et al. eq. 17), so a block's coarse score bounds every score inside it. aligned=True instead
    gives each cell the maximum of the fixed f x f block it belongs to (a lower-resolution grid, as Olson describes
    it); that is not a bound for points that do not sit at the start of their block."""
    if aligned:
        n0, n1 = (-(-np.array(L.shape) // f)) * f
        P = np.full((n0, n1), L.min(), L.dtype)
        P[:L.shape[0], :L.shape[1]] = L
        B = P.reshape(n0 // f, f, n1 // f, f).max((1, 3))
        return np.repeat(np.repeat(B, f, 0), f, 1)[:L.shape[0], :L.shape[1]]
    return ndimage.maximum_filter(L, size=f, origin=-(f // 2), mode="nearest")


def angle_step(res, d_max):
    """eq-dtheta: the rotation that moves a point at range d_max by one cell (Hess et al. eq. 7)."""
    return np.arccos(1 - res ** 2 / (2 * d_max ** 2))


def _score(L, I, J, a, b):
    """sum_k L[I_k + a, J_k + b] for every shift pair in a (A,) x b (B,): eq-csm-score on the lattice. Shifts are evenly
    spaced and increase; an index outside the table reads the nearest cell of its edge."""
    n0, n1 = L.shape
    inside = (I + a[0] >= 0) & (J + b[0] >= 0) & (I + a[-1] < n0) & (J + b[-1] < n1)
    if inside.any():
        (da, db), (s0, s1) = (int(x[-1] - x[0]) // max(len(x) - 1, 1) for x in (a, b)), L.strides
        W = np.lib.stride_tricks.as_strided(L, (n0, n1, len(a), len(b)), (s0, s1, da * s0, db * s1), writeable=False)
        S = W[I[inside] + a[0], J[inside] + b[0]].sum(0, dtype=np.float64)              # W[i, j] = L[i + da m, j + db n]
        return S if inside.all() else S + _score(L, I[~inside], J[~inside], a, b)
    ii = np.clip(I[:, None] + a[None, :], 0, n0 - 1)
    jj = np.clip(J[:, None] + b[None, :], 0, n1 - 1)
    return L[ii[:, :, None], jj[:, None, :]].sum(0, dtype=np.float64)


def _two_level(L, cells, w, f, aligned=False):
    """Olson's search over the shifts -w .. w of the cells (angles, points, 2). Returns the best (angle, row shift, column
    shift), its score, the number of poses scored, and the number of blocks with a pose above their bound."""
    kernel = None if aligned else _native.load("grid")
    found = kernel and kernel.search(L, cells, w, f)
    if found:
        return found
    M, shifts = bound_table(L, f, aligned), np.arange(-w, w + 1)
    starts = shifts[::f]                                       # block (a0, b0) holds shifts a0 .. a0 + f - 1
    C = np.stack([_score(M, ij[:, 0], ij[:, 1], starts, starts) for ij in cells])
    score, best, n, violations = -np.inf, None, C.size, 0
    for o in np.argsort(C, axis=None, kind="stable")[::-1]:
        t, ia, ib = np.unravel_index(o, C.shape)
        if C[t, ia, ib] < score:
            break
        a, b = shifts[ia * f:(ia + 1) * f], shifts[ib * f:(ib + 1) * f]
        S = _score(L, cells[t][:, 0], cells[t][:, 1], a, b)
        n += S.size
        violations += int(S.max() > C[t, ia, ib] + 1e-6)
        k = np.unravel_index(np.argmax(S), S.shape)
        if S[k] > score:
            score, best = S[k], (t, a[k[0]], b[k[1]])
    return best, score, n, violations


def correlate(table, P, x0, win_xy, win_th, dth, coarse=None, aligned=False, keep_surface=False):
    """Correlative scan matching (eq-csm-score): the pose in the window around x0 = (x, y, theta) that maximises the
    sum of table log-likelihoods of the scan points P (n, 2). Translations step by one table cell, rotations by dth.
    coarse=None: every pose is scored (brute force, 2D slices). coarse=f: Olson's two-level search, scoring f x f blocks
    of translations with the bound table first and opening blocks in order of their bound until the bound falls below
    the best full score (exact when the bound holds). Returns (pose, score, info)."""
    w, ths = _window(table.res, x0, win_xy, win_th, dth)
    shifts = np.arange(-w, w + 1)
    I0 = table.index(np.stack([transform((x0[0], x0[1], th), P) for th in ths]))      # 2D slices: rotate once per angle
    info = {"evaluated": 0, "full": len(ths) * len(shifts) ** 2}
    if coarse is None:
        S = np.stack([_score(table.L, ij[:, 0], ij[:, 1], shifts, shifts) for ij in I0])
        info["evaluated"] = S.size
        k = np.unravel_index(np.argmax(S), S.shape)
        best, score = (k[0], shifts[k[1]], shifts[k[2]]), S[k]
        if keep_surface:
            info["surface"], info["ths"], info["shifts"] = S, ths, shifts
    else:
        best, score, n, info["bound_violations"] = _two_level(table.L, I0, w, coarse, aligned)
        info["evaluated"] = n
    return _on_lattice(best, table.res, x0, w, ths, info), float(score), info


def _window(res, x0, win_xy, win_th, dth):
    """The search window: translations of up to w cells, and the angles."""
    nth = int(round(win_th / dth))
    return int(round(win_xy / res)), x0[2] + dth * np.arange(-nth, nth + 1)


def _on_lattice(best, res, x0, w, ths, info):
    """The pose at index `best` of the window; notes the index, and whether it lies on the edge of the window."""
    t, a, b = best
    info["index"] = (int(t), int(a), int(b))
    info["edge"] = abs(a) == w or abs(b) == w or t in (0, len(ths) - 1)
    return np.array([x0[0] + a * res, x0[1] + b * res, ths[t]])


def _match_cuda(ref, P, x0, res, sigma, d_max, box, win_xy, win_th, dth, coarse, pad=2):
    """Table, correlate and local_surface (k = 1) in one call on the GPU: (pose, score, info, surface), equal to theirs.
    None when CUDA is off or the kernel leaves this match to the CPU."""
    gpu, r = _native.cuda("grid"), max(int(np.ceil(d_max / res)), 1)
    if gpu is None or coarse is None or r > 64:                # so wide a table does not fit the kernel's integers
        return None
    (origin, n), (w, ths) = _frame(box, res, pad), _window(res, x0, win_xy, win_th, dth)
    V, floor = _stamp(r, res, sigma, d_max)
    found = gpu.match(ref, P, ths, x0, origin, tuple(n.tolist()), res, dth, V, floor, w, coarse, pad)
    if found is None:
        return None
    best, score, evaluated, violations, S = found
    info = {"evaluated": evaluated, "full": len(ths) * (2 * w + 1) ** 2, "bound_violations": violations}
    return _on_lattice(best, res, x0, w, ths, info), score, info, S


def local_surface(table, P, pose, dth, k=3):
    """Scores on the (2k+1)^3 lattice around a lattice pose, axes (theta, x, y)."""
    shifts = np.arange(-k, k + 1)
    S = np.stack([_score(table.L, *table.index(transform((pose[0], pose[1], pose[2] + m * dth), P)).T, shifts, shifts)
                  for m in shifts])
    return S, shifts


def olson_covariance(S, res, dth):
    """eq-olson-cov: Sigma = K / s - u u^T / s^2 over the sampled poses, each weighted by exp(score - max), with poses
    as offsets (x, y, theta) from the centre of the surface. Returns (mean offset, covariance)."""
    k = (S.shape[0] - 1) // 2
    g = np.arange(-k, k + 1)
    T, X, Y = np.meshgrid(g * dth, g * res, g * res, indexing="ij")
    w = np.exp(S - S.max()).ravel()
    V = np.stack([X.ravel(), Y.ravel(), T.ravel()], 1)
    s, u = w.sum(), w @ V
    return u / s, (V.T * w) @ V / s - np.outer(u, u) / s ** 2


def laplace_fit(S, res, dth, k=1):
    """eq-laplace: a quadratic fitted by least squares to the scores of the (2k+1)^3 lattice around the peak,
    score ~ c + g^T d - d^T H d / 2 in d = (x, y, theta). Returns the stationary point (the sub-cell refinement) and
    H^-1, the covariance of the Gaussian with this log-density. None when the fit is not concave."""
    c = (S.shape[0] - 1) // 2
    S = S[c - k:c + k + 1, c - k:c + k + 1, c - k:c + k + 1]
    g = np.arange(-k, k + 1)
    T, X, Y = np.meshgrid(g * dth, g * res, g * res, indexing="ij")
    d = np.stack([X.ravel(), Y.ravel(), T.ravel()], 1)
    iu = np.triu_indices(3)
    A = np.c_[np.ones(len(d)), d, (d[:, :, None] * d[:, None, :])[:, iu[0], iu[1]]]
    coef = np.linalg.lstsq(A, S.ravel(), rcond=None)[0]
    Q = np.zeros((3, 3))
    Q[iu] = coef[4:]
    H = -(Q + Q.T)                                             # score = c + g.d + d^T Q_sym d with Q_sym = (Q+Q^T)/2
    if np.any(np.linalg.eigvalsh(H) <= 0):
        return None, None
    return np.linalg.solve(H, coef[1:4]), np.linalg.inv(H)


def match(ref, P, x0, res=0.1, sigma=0.2, d_max=0.6, win_xy=2.0, win_th=np.radians(6.0), dth=None, coarse=8,
          refine=True):
    """Match scan P (its own frame) against reference points ref (the frame of x0's origin), from the guess x0:
    table, two-level search, then sub-cell refinement and covariance from the score surface (eq-laplace).
    Returns pose, covariance (or None), and the search info."""
    if dth is None:
        dth = angle_step(res, np.linalg.norm(P, axis=1).max())
    Q = transform(x0, P)
    lo = np.minimum(ref.min(0), Q.min(0)) - win_xy - 1.0
    hi = np.maximum(ref.max(0), Q.max(0)) + win_xy + 1.0
    found = _match_cuda(ref, P, x0, res, sigma, d_max, np.r_[lo, hi], win_xy, win_th, dth, coarse)
    if found:
        pose, score, info, S = found
    else:
        table = Table(ref, res, sigma, d_max, np.r_[lo, hi])
        pose, score, info = correlate(table, P, x0, win_xy, win_th, dth, coarse)
    info["score"], info["dth"], info["n"] = score, dth, len(P)
    cov = None
    if refine:
        if not found:
            S, _ = local_surface(table, P, pose, dth, k=1)
        info["olson_mean"], info["olson_cov"] = olson_covariance(S, res, dth)
        d, cov = laplace_fit(S, res, dth)
        if d is not None and np.all(np.abs(d) <= [res, res, dth]):
            pose = pose + d
    return pose, cov, info


# ---------- a 2D pose graph (GTSAM Pose2) ----------


def cov_tangent(rel, cov):
    """Covariance of a match in (x, y, theta), translation perturbed in the reference frame, converted to GTSAM's Pose2
    tangent, where the perturbation is applied on the right, T Exp(d): to first order d_xy = R(theta)^T dt (eq-cov-right)."""
    J = np.eye(3)
    c, s = np.cos(rel[2]), np.sin(rel[2])
    J[:2, :2] = [[c, s], [-s, c]]
    return J @ cov @ J.T


def pose_graph(x0, edges, prior_sigma=1e-6, huber=None):
    """Optimise planar poses with GTSAM. x0 (N, 3) initial poses; edges: list of (i, j, rel, cov, robust) with rel the
    pose of j seen from i and cov its covariance in (x, y, theta) as returned by match. Pose 0 is held by a tight
    prior. robust=True edges get a Huber kernel of width `huber` (whitened units). Returns (N, 3)."""
    import gtsam
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for k, x in enumerate(x0):
        v.insert(k, gtsam.Pose2(*x))
    g.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(*x0[0]), gtsam.noiseModel.Isotropic.Sigma(3, prior_sigma)))
    for i, j, rel, cov, robust in edges:
        nm = gtsam.noiseModel.Gaussian.Covariance(cov_tangent(rel, cov))
        if robust and huber:
            nm = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(huber), nm)
        g.add(gtsam.BetweenFactorPose2(i, j, gtsam.Pose2(*rel), nm))
    r = gtsam.LevenbergMarquardtOptimizer(g, v, gtsam.LevenbergMarquardtParams()).optimize()
    return np.array([[r.atPose2(k).x(), r.atPose2(k).y(), r.atPose2(k).theta()] for k in range(len(x0))])
