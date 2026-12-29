"""LiDAR odometry and LiDAR-inertial estimation (chapter 26): constant-velocity de-skewing, a voxel local map,
scan-to-map point-to-plane registration, and the iterated Kalman update of FAST-LIO2.

Conventions as in registration.py: T_WS maps scan points into the world (map) frame, updates xi = (rho, phi) are
applied on the left, T <- (Exp(phi), rho) T. A relative motion T_delta = T_{k-1}^-1 T_k is the pose of scan k in the
frame of scan k-1.
"""
import numpy as np
from ..core._lazy import njit, numba         # numba.njit(cache=True), applied at first call: numba is optional
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from ..core.lie_single import exp_se3, exp_so3, jr_so3, log_se3, log_so3
from ..core.pose import carry_covariance, hat, odometry_covariance, rigid_fault, transform
from ..core.types import Health
from ..sensors.imu import ImuCheck
from .. import _native
from ..frontend import registration as rg


# eq-planar: a neighbourhood is used only if it is a plane: thinner than PLANAR_GATE times its width
# (lambda_min <= 0.1 lambda_mid) and not a line (lambda_mid >= 0.05 lambda_max), eigenvalues of its covariance
PLANAR_GATE, LINE_GATE = 0.1, 0.05


# ---------- de-skewing ----------

def deskew_cv(P, s, T_delta, alpha=1.0, s_ref=0.5):
    """eq-deskew-cv: de-skew a sweep with the previous frame's motion T_delta, assuming the sweep lasts one frame
    interval. Over a fraction (s - s_ref) of the sweep the sensor moves by that fraction of the frame's twist, so the
    velocity is the translation and rotation vector of T_delta per sweep (KISS-ICP eqs. 2 to 4). alpha = -1 applies
    it in the wrong time direction."""
    return rg.deskew(P, s, T_delta[:3, 3], log_so3(T_delta[:3, :3]), alpha, s_ref, period=1.0)


def skew(P, s, v, w, s_ref=0.5, period=0.1):
    """The sensor model that eq-deskew inverts: a point p_ref (in the frame at s_ref) is measured at sweep fraction s
    from the pose (Exp(w tau), v tau), tau = (s - s_ref) period, as Exp(-w tau) (p_ref - v tau). Used to give real
    scans a known skew."""
    tau = (s - s_ref) * period
    return rg.deskew(P - tau[:, None] * v, s, np.zeros(3), -np.asarray(w, float), 1.0, s_ref, period)


# ---------- clouds and the local map ----------

def kitti_vertical_correction(P, deg=0.205):
    """Raise every point's elevation by `deg` degrees: rotate it about the horizontal axis p x z. KISS-ICP's KITTI
    reader applies this to every scan (kiss_icp/datasets/kitti.py, _correct_kitti_scan, value 0.205 deg); the
    lab checks this function against it."""
    ax = np.cross(P, [0.0, 0.0, 1.0])
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    a = np.radians(deg)
    return P * np.cos(a) + np.cross(ax, P) * np.sin(a) + ax * (ax * P).sum(1, keepdims=True) * (1 - np.cos(a))




def voxel_keys(P, size):
    """One int64 for each point of P (N, 3), the same for two points exactly when they lie in one voxel of edge `size`. While every point is
    within 2^20 voxels of the origin on every axis, it holds the voxel's three indices, 21 bits each, and keys of two calls can be compared.
    Further out (map coordinates: a northing of 5000 km is 10^7 voxels of 0.5 m) it numbers the voxels within these points only."""
    ijk = np.floor(P / size).astype(np.int64)
    ijk += 1 << 20
    if not np.bitwise_or.reduce(ijk, axis=None) >> 21:         # every index fits its 21 bits: one pass that says so
        return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
    low = ijk.min(0)
    x, y, z = (int(h) - int(l) + 1 for l, h in zip(low, ijk.max(0)))
    if x * y * z < 2 ** 63:                                    # one number per voxel of the points' box, as in registration.voxel_downsample
        ijk -= low
        return (ijk[:, 0] * y + ijk[:, 1]) * z + ijk[:, 2]
    return np.unique(ijk, axis=0, return_inverse=True)[1].ravel()


def keep_first_per_voxel(P, size, n=1, keys=None):
    """The first n points (in array order) of every voxel, original coordinates kept (KISS-ICP, Sec. III-B)."""
    kernel = _native.load("lidar") if n == 1 and keys is None and np.ndim(size) == 0 and P.dtype == float and P.shape[1:] == (3,) else None
    rows = kernel and kernel.keep_first(P, size)
    if rows is not None:
        return rows
    k = voxel_keys(P, size) if keys is None else keys
    order = np.argsort(k, kind="stable")
    ks = k[order]
    start = np.r_[True, ks[1:] != ks[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(ks)), 0))
    return np.sort(order[np.arange(len(ks)) - first < n])


def keep_central_per_voxel(P, size):
    """Indices, in array order, of one point per voxel of edge `size`: the one nearest the voxel's centre (of two equally near, the first). Which point
    it is does not hang on the order of the array, as keep_first_per_voxel's does."""
    kernel = _native.load("lidar") if np.ndim(size) == 0 and P.dtype == float and P.shape[1:] == (3,) else None
    rows = kernel and kernel.keep_central(P, size)
    if rows is not None:
        return rows
    order = np.argsort(((P - (np.floor(P / size) + 0.5) * size) ** 2).sum(1), kind="stable")
    return np.sort(order[keep_first_per_voxel(P[order], size)])


class LocalMap:
    """Registered points in the world frame: at most `per_voxel` per voxel of edge `voxel`, the oldest kept, and only
    within `max_range` of the last sensor position. `tree` is a k-d tree over P, built when it is first asked for
    after an update (None before the first one). The compiled registration uses a voxel grid instead."""

    def __init__(self, voxel=0.5, per_voxel=2, max_range=100.0, newest=False):
        self.voxel, self.per_voxel, self.max_range, self.newest = voxel, per_voxel, max_range, newest
        self.P = np.zeros((0, 3))
        self._index = None                 # what has been built over the present P: "tree", "grid"

    @property
    def tree(self):
        if self._index is not None and "tree" not in self._index:
            self._index["tree"] = cKDTree(self.P, balanced_tree=False, compact_nodes=False)
        return self._index and self._index["tree"]

    def _grid(self):
        """The compiled twin of `tree`, or None: switched off, not built, or a map that it does not take."""
        kernel = _native.load("lidar")
        if kernel is None or self._index is None:
            return None
        if "grid" not in self._index:
            made = kernel.update(self.P, np.zeros((0, 3)), self.voxel, np.inf, np.zeros(3), np.inf)
            self._index["grid"] = made and made[1]
        return self._index["grid"]

    def __getstate__(self):                # copies and pickles build their own index
        return {**self.__dict__, "_index": None if self._index is None else {}}

    def add(self, Pw, origin):
        kernel = _native.load("lidar")
        made = kernel and kernel.update(*((Pw, self.P) if self.newest else (self.P, Pw)), self.voxel, self.per_voxel,
                                        origin, self.max_range, None if self.newest else (self._index or {}).get("grid"))
        if made:
            self.P, self._index = made[0], {"grid": made[1]}
            return
        P = np.vstack([Pw, self.P] if self.newest else [self.P, Pw])
        P = P[keep_first_per_voxel(P, self.voxel, self.per_voxel)]
        self.P = P[np.einsum("ij,ij->i", P - origin, P - origin) < self.max_range ** 2]
        self._index = {}


def plane_fit(Q):
    """Unit normals and centroids of k-point neighbourhoods Q (n, k, 3), by PCA: the eigenvector of the smallest
    eigenvalue of each covariance; and whether each passes eq-planar."""
    c = Q.mean(1)
    D = Q - c[:, None]
    lam, V = np.linalg.eigh(np.einsum("nki,nkj->nij", D, D))
    planar = (lam[:, 0] <= PLANAR_GATE * lam[:, 1]) & (lam[:, 1] >= LINE_GATE * lam[:, 2])
    return V[:, :, 0], c, planar


# ---------- scan-to-map registration ----------

def gm_weight(r, c):
    """eq-gm: Geman-McClure weight c^2 / (c^2 + r^2)^2 for iteratively reweighted least squares (unit at r = 0)."""
    return (c * c / (c * c + r * r)) ** 2


def p2pl_weighted_step(P, N, C, w, o=np.zeros(3)):
    """eq-p2pl-w: weighted Gauss-Newton step for residuals r = n . (p - c). The update rotates about the point o
    (the sensor position), so the Jacobian rows are (n, (p - o) x n); with o = 0 this is chapter 24's eq-p2pl-jac.
    Apply the result with apply_about."""
    r = np.einsum("ij,ij->i", N, P - C)
    J = np.hstack([N, np.cross(P - o, N)])
    H = J.T @ (w[:, None] * J)
    return -np.linalg.solve(H, J.T @ (w * r)), H, r


def apply_about(xi, T):
    """eq-update-about: T <- (Exp(phi), rho) applied about the sensor position t of T: R <- Exp(phi) R, t <- t + rho.
    A point p moves to Exp(phi) (p - t) + t + rho.
    R is projected back onto SO(3) (nearest rotation, by SVD): with the constant-velocity prediction
    T0 = T_k-1 (T_k-2^-1 T_k-1) and the transpose as inverse, a deviation from orthonormality roughly doubles every
    frame and, unprojected, reaches 1e-3 after about 35 frames (ledger.md, D3)."""
    out = T.copy()
    U, _, Vt = np.linalg.svd(rg.rotvec_to_R(xi[3:]) @ T[:3, :3])
    out[:3, :3] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    out[:3, 3] = T[:3, 3] + xi[:3]
    return out


def scan_to_map_step(P, lmap, max_dist, o, k=5, kernel=None):
    """One iteration of scan-to-map registration, written for reading: P are the scan points moved into the world by
    the current guess, o the guessed sensor position. Match each point to the plane through its k nearest map points
    (all k within max_dist and passing eq-planar), weight the residuals by eq-gm, and return the Gauss-Newton update
    xi (to apply with apply_about) and the number of matches. scan_to_map runs the same arithmetic compiled."""
    d, j = lmap.tree.query(P, k, distance_upper_bound=max_dist)
    ok = np.nonzero(np.isfinite(d[:, -1]))[0]
    N, C, planar = plane_fit(lmap.P[j[ok]])
    N, C, P = N[planar], C[planar], P[ok[planar]]
    r = np.einsum("ij,ij->i", N, P - C)
    xi, _, _ = p2pl_weighted_step(P, N, C, gm_weight(r, kernel or max_dist / 3), o)
    return xi, len(r)


@njit(cache=True)
def _smallest_eigvec(s00, s01, s02, s11, s12, s22):
    """Unit eigenvector of the smallest eigenvalue of the symmetric 3x3 matrix with the given upper triangle: the
    eigenvalue in closed form (trigonometric solution of the characteristic cubic), the vector as the longest cross
    product of two rows of S - lambda I. Written in scalars: np.linalg.eigh per point is about ten times slower."""
    q = (s00 + s11 + s22) / 3
    p1 = s01 * s01 + s02 * s02 + s12 * s12
    p = np.sqrt(((s00 - q) ** 2 + (s11 - q) ** 2 + (s22 - q) ** 2 + 2 * p1) / 6)
    if p < 1e-15:
        return 0.0, 0.0, 1.0, False
    b00, b11, b22, b01, b02, b12 = (s00 - q) / p, (s11 - q) / p, (s22 - q) / p, s01 / p, s02 / p, s12 / p
    det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
    r = min(1.0, max(-1.0, det / 2))
    phi = np.arccos(r) / 3
    lam, lmax = q + 2 * p * np.cos(phi + 2 * np.pi / 3), q + 2 * p * np.cos(phi)
    planar = PLANAR_GATE * (3 * q - lam - lmax) >= lam and 3 * q - lam - lmax >= LINE_GATE * lmax  # eq-planar
    a00, a11, a22 = s00 - lam, s11 - lam, s22 - lam
    c = ((s01 * s12 - s02 * a11, s02 * s01 - a00 * s12, a00 * a11 - s01 * s01),      # row 0 x row 1
         (s01 * a22 - s02 * s12, s02 * s02 - a00 * a22, a00 * s12 - s01 * s02),      # row 0 x row 2
         (a11 * a22 - s12 * s12, s12 * s02 - s01 * a22, s01 * s12 - a11 * s02))      # row 1 x row 2
    best, k = -1.0, 0
    for i in range(3):
        nn = c[i][0] ** 2 + c[i][1] ** 2 + c[i][2] ** 2
        if nn > best:
            best, k = nn, i
    s = 1.0 / np.sqrt(best)
    return c[k][0] * s, c[k][1] * s, c[k][2] * s, planar


@njit(cache=True)
def _p2pl_normal_equations(P, Q, c, o):
    """Fused, compiled form of plane_fit + gm_weight + p2pl_weighted_step for one iteration: returns H = J^T W J and
    g = J^T W r over the neighbourhoods that pass eq-planar, and their number. tests/test_lio.py checks it against the numpy functions above."""
    H, g = np.zeros((6, 6)), np.zeros(6)
    J = np.zeros(6)
    k, used = Q.shape[1], 0
    for i in range(P.shape[0]):
        m0 = m1 = m2 = 0.0
        for a in range(k):
            m0 += Q[i, a, 0]; m1 += Q[i, a, 1]; m2 += Q[i, a, 2]
        m0 /= k; m1 /= k; m2 /= k
        s00 = s01 = s02 = s11 = s12 = s22 = 0.0
        for a in range(k):
            d0, d1, d2 = Q[i, a, 0] - m0, Q[i, a, 1] - m1, Q[i, a, 2] - m2
            s00 += d0 * d0; s01 += d0 * d1; s02 += d0 * d2; s11 += d1 * d1; s12 += d1 * d2; s22 += d2 * d2
        n0, n1, n2, planar = _smallest_eigvec(s00, s01, s02, s11, s12, s22)
        if not planar:
            continue
        used += 1
        r = n0 * (P[i, 0] - m0) + n1 * (P[i, 1] - m1) + n2 * (P[i, 2] - m2)
        p0, p1, p2 = P[i, 0] - o[0], P[i, 1] - o[1], P[i, 2] - o[2]
        w = (c * c / (c * c + r * r)) ** 2
        J[0], J[1], J[2] = n0, n1, n2
        J[3], J[4], J[5] = p1 * n2 - p2 * n1, p2 * n0 - p0 * n2, p0 * n1 - p1 * n0
        for u in range(6):
            g[u] += w * r * J[u]
            for v in range(6):
                H[u, v] += w * J[u] * J[v]
    return H, g, used


def _p2pl_normal_equations_numpy(P, Q, c, o):
    """_p2pl_normal_equations with NumPy's batched calls, for a machine without Numba: the same sums to rounding."""
    N, C, planar = plane_fit(Q)
    N, C, P = N[planar], C[planar], P[planar]
    r = np.einsum("ij,ij->i", N, P - C)
    J = np.hstack([N, np.cross(P - o, N)])
    w = gm_weight(r, c)
    return J.T @ (w[:, None] * J), J.T @ (w * r), len(r)


def scan_to_map(src, lmap, T0, max_dist=1.0, k=5, max_iter=50, tol=1e-4, kernel=None, keep=None):
    """Register scan points src (sensor frame) to the local map from the guess T0 = T_WS: each point is matched to
    the plane through its k nearest map points, kept if all k lie within max_dist, and weighted by eq-gm with scale
    max_dist / 3. Returns T_WS and a dict: iterations, inliers, H (the Hessian), share (inliers over scan points) and
    stopped: "tol", "max_iter" (ordinary on real scans, a fifth to a third of them) or "too_few_pairs", where the matches
    cannot fix a pose and T_WS is T0 itself, share 0.
    keep: the projection that weak_directions gives, for the directions that the scan does not hold. Every step is then the least-squares step among those that are
    orthogonal to the weak directions in (rho, phi) about the sensor, a metre and a radian alike, so that the pose stays at T0 there (a constrained step, as in
    X-ICP, Tuna et al. 2024; the idea is Zhang, Kaess and Singh 2016). The H that is returned is zero along the weak directions: nothing there was measured."""
    if keep is not None:
        free = np.linalg.svd(np.eye(6) - keep)[0][:, 6 - round(np.trace(keep)):]     # orthogonal to every weak direction: what a step may be
    T, H, n, it, stopped = T0.copy(), None, 0, 0, "max_iter"
    c, grid = kernel or max_dist / 3, lmap._grid()
    for it in range(1, max_iter + 1):
        P = transform(T, src)
        if grid:
            matched, *eqs = grid.normal_equations(P, k, max_dist, c, T[:3, 3], PLANAR_GATE, LINE_GATE)
            if matched < 6:
                stopped = "too_few_pairs"
                break
            H, g, n = eqs
        else:
            d, j = lmap.tree.query(P, k, distance_upper_bound=max_dist)
            ok = np.isfinite(d[:, -1])
            if ok.sum() < 6:
                stopped = "too_few_pairs"
                break
            equations = _p2pl_normal_equations if numba() else _p2pl_normal_equations_numpy
            H, g, n = equations(P[ok], lmap.P[j[ok]], c, T[:3, 3])
        if n < 6:
            stopped = "too_few_pairs"
            break
        try:
            xi = -np.linalg.solve(H, g) if keep is None else -free @ np.linalg.solve(free.T @ H @ free, free.T @ g)       # eq-p2pl-w
        except np.linalg.LinAlgError:                                 # a perfect floor and nothing else
            stopped = "too_few_pairs"
            break
        T = apply_about(xi, T)
        if np.linalg.norm(xi[:3]) < tol and np.linalg.norm(xi[3:]) < tol:
            stopped = "tol"
            break
    if stopped == "too_few_pairs":                                    # the last step threw the scan off the map: forget it
        T, H, n = T0.copy(), None, 0
    if keep is not None and H is not None:
        H = keep.T @ H @ keep
    return T, {"iterations": it, "inliers": n, "H": H, "share": n / max(len(src), 1), "stopped": stopped}


def weak_directions(H, P, o, lmap, max_dist, least=10.0, part=0.04):
    """What a registration does not hold. H: its Hessian for (rho, phi) as in scan_to_map; P: the scan's points in the world, o the sensor's position.
    Moving the pose along a direction moves every point that has neighbours in the map; H counts how much of this the planes see, in points.
    A direction is weak if they see less than `least` points' worth, or less than `part` of the matched points: noise tilts the normals, so that a corridor
    without an end seems to hold the way along it, with up to 2 % of its points at 2 cm of noise. At 5 cm it can be 7 %, and the corridor is taken for held. On
    KITTI 00 every direction has 10 % and 63 points or more. An end wall with less than `part` of the points is not used.
    lmap: a LocalMap, or anything else with the tree of the points, as a registration.Cloud.
    Returns the weak directions (k, 6), scaled to move the points by 1 m (rms), and the projection (6, 6) of (rho, phi) onto the others."""
    grid = getattr(lmap, "_grid", None)
    q = P[np.isfinite(((grid and grid()) or lmap.tree).query(P, 5, distance_upper_bound=max_dist)[0][:, -1])] - o
    if not len(q):                                                   # no point near a surface: nothing is held
        return np.eye(6), np.zeros((6, 6))
    A, C = np.eye(6), q.T @ q / len(q)                               # (rho, phi) A (rho, phi)^T: the mean square motion of the points
    A[3:, :3] = hat(q.mean(0))
    A[:3, 3:], A[3:, 3:] = A[3:, :3].T, np.trace(C) * np.eye(3) - C
    A[np.diag_indices(6)] *= 1 + 1e-9                                # points on one line: a turn about it moves none of them
    seen, V = eigh(H, A)
    V = V[:, seen < max(least, part * np.trace(H[:3, :3]))]
    return V.T, np.eye(6) - V @ V.T @ A


def registration_covariance(src, T, lmap, max_dist):
    """Covariance (6, 6) of the pose (rho, phi), as scan_to_map updates it, from one registration of the scan points src (sensor frame) at T:
    sigma^2 (J^T W J)^-1 with the weights W of eq-gm and sigma^2 the variance that the weighted residuals show. None where fewer than 7 points match or
    the planes do not fix a pose. It takes the matches for independent and the map for exact, and both are not so: see Odometry.COV_SCALE."""
    z, H, w = p2pl_rows(transform(T, src), src, T[:3, :3], lmap, max_dist)
    if len(z) < 7:
        return None
    J = np.hstack([H[:, 3:6], H[:, :3] @ T[:3, :3].T])
    try:
        return w @ z ** 2 / (len(z) - 6) * np.linalg.inv(J.T @ (w[:, None] * J))
    except np.linalg.LinAlgError:
        return None


FLOOR = 1e-6 * np.eye(6)                                             # (1 mm)^2 and (1 mrad)^2: of a pose that is known by definition, never zero
UNSEEN = np.diag([100.0] * 3 + [1.0] * 3)                            # m^2 and rad^2 of a step that nothing measured


def _scaled(cov, scale):
    D = np.sqrt(np.repeat(scale, 3))
    return cov * np.outer(D, D)


class _ScanToMap:
    """What Odometry and LIO have in common: the map, and the judgement of every scan."""
    window, patience = None, 0                                       # patience: scans in a row that _belongs may refuse
    src_central = False

    def _source(self, merge):
        """The registration points among the points that go into the map: one per voxel of voxel_src."""
        return merge[(keep_central_per_voxel if self.src_central else keep_first_per_voxel)(merge, self.voxel_src)]

    def _begin(self, lmap, min_share):
        self.lmap = lmap if lmap is not None else LocalMap()
        self.min_share, self.poses, self.share, self.weak, self.lost, self.slipped = min_share, [], [], [], [], []
        self.start = 0                                               # the scan the map begins with
        self.fresh = not len(self.lmap.P)                            # nothing but that scan is in the map, and nothing has matched it yet
        self.good, self.refused = 0.0, 0                             # share of the last scan that went into the map; matching scans refused since
        self.piece = 0                                               # one more each time the map goes on in a place that nothing has measured

    def _belongs(self, share):
        """Whether a scan with this share may change the map: not if it is too low and has fallen by a fifth since the last scan that did. A scan from elsewhere
        does this, and so does one that found the wrong place. After `patience` of them in a row the scan is let in: a fast robot sees new ground, and a
        map that does not follow is soon lost."""
        return share > 0 and (share >= self.min_share or share >= 0.8 * self.good or self.refused >= self.patience)

    def _finish(self, T, merge, share, weak):
        """Judge a scan with pose T and put its points `merge` into the map if they belong there. share is 0 if it could not be registered. It is let in all the
        same if the map has never matched anything and holds less than this scan: the map then began with a blocked scan, and begins again."""
        let_in = self._belongs(share) or not self.poses
        self.slipped.append(share < self.min_share and not share >= 0.8 * self.good > 0)
        if let_in:
            self.fresh = self.fresh and not self.poses
            self.piece += self.patience > 0 and self.slipped[-1] and bool(self.poses)
        elif self.fresh and len(merge) > len(self.lmap.P):
            self.lost[self.start] = True                             # nothing ever matched the scan that the map began with
            self.lmap.P, self.start = np.zeros((0, 3)), len(self.poses)
            self.piece += 1
            let_in = True
        if let_in:
            self.good, self.refused = share if self.poses else 0.0, 0
            if self.window == 1:
                self.lmap.P = np.zeros((0, 3))
            self.lmap.add(transform(T, merge), T[:3, 3])
        elif share:
            self.refused += 1
        self.share.append(share)
        self.weak.append(weak if share else np.eye(6))
        self.lost.append(share < self.min_share or len(self.weak[-1]) > 0)
        self.poses.append(T)
        return T

    def health(self):
        """types.Health of the last scan. The piece rises where a map that nothing had matched is thrown away, and in Odometry where a scan that slipped is
        let into the map after `patience` others: what follows may sit in the wrong place. With an IMU a scan that matches badly stays in its piece."""
        if not self.poses:
            return Health("lost", 0, "no scan yet")
        share, weak = self.share[-1], len(self.weak[-1])
        if share < self.min_share:
            return Health("lost", self.piece, f"{share:.0%} of the scan match the map, {self.min_share:.0%} are asked" if share else "the scan could not be registered")
        if weak:
            return Health("weak", self.piece, f"the scan does not hold {weak} of the 6 directions of the pose")
        return Health("ok", self.piece)


class Odometry(_ScanToMap):
    """Scan-to-map LiDAR odometry: constant-velocity prediction, optional de-skew, registration, map update.
    window=1 turns it into scan-to-scan (the map holds only the previous scan).
    The prediction is the last motion that was measured. With the times of the scans it is scaled on SE(3) by the time since the scan before over the time that the motion
    took, so that scans that are missing do not slow it down; without them the scans are taken to be evenly spaced.
    The voxel sizes, m, are those of a street. In rooms take 0.25 for both, or too few points are left and the poses jitter.
    Three lists judge every scan. share: the matched fraction. weak: the directions of the pose that the scan does not hold (weak_directions), all six if
    it could not be registered; in a corridor the way along it. lost: whether share fell below min_share or anything is weak. A lost scan's pose is not to be
    trusted, or not along what is weak. A fourth list, slipped, is the part of lost that may have moved everything after it: the share is below min_share and has
    fallen by a fifth, or nothing matched. lidar_slam holds the odometry loosely there.
    hold_weak: along a weak direction the registration can follow the noise. With True such a scan is registered once more with steps along the other directions only
    (scan_to_map's keep), and the pose there is the prediction: right in a tunnel without an end, where nothing else is known. Off by default, because a direction
    with little support is not always unmeasured: with LOAM's planar points on KITTI 00, holding made the drift worse (docs/known-issues.md).
    When nothing could be registered, the pose is the prediction and the scan stays out of the map. A scan whose share is below min_share and has fallen by a
    fifth stays out too, for up to `patience` (3) scans in a row. The scan after one that stayed out is matched coarse to fine, and the step to it is not taken for the speed.
    When these are over the map takes the next one, and all poses from there on may sit in the wrong place, however well they match each other.
    A map that nothing ever matched and that holds less than such a scan is thrown away and begins again with it: the first scan was blocked.
    The 0.49 lies between the scans of KITTI 00 (0.53 and more) and scans from elsewhere in the same city (0.48 and less) with the settings below; other
    sensors and settings need their own.
    Of the points in a voxel of voxel_src the registration takes the first in array order, or with src_central=True the one nearest the voxel's centre.
    KITTI's files run from the top beam down, so there the first is the highest beam's, and with it the rotation drifts more: on frames 2270 to
    4540 of KITTI 00, run from scan 2270, src_central=True lowers KITTI's translation error from 0.97 to 0.83 % (KISS-ICP: 0.78) and leaves the ATE.
    It also lets the share of a scan rise by some 2 points, that of a scan from elsewhere too: one of 150 reached 0.50, above min_share. Give
    step the times of the scans with it: over 16 drives, 15 of them with 10 or 30 % of the scans left out, the drift is then lower in all (0.48 to 0.51 against
    0.51 to 0.53 %) and fewer scans are lost (137 against 196), but without the times it finds its way after a gap less often. Only KITTI's HDL-64 was looked at.
    covariance=True: gather cov and step_cov for pose_covariance and twist; the poses do not change by it. A step's covariance is that of its
    registration (registration_covariance), a metre along a weak direction, UNSEEN where nothing was registered. It takes the matches for independent
    and the map for exact, so COV_SCALE inflates it: on KITTI 00 (HDL-64, streets) the mean NEES per degree of freedom of the motion over 50 and 100
    scans against ORB-SLAM3 with two cameras is up to 32 (position) and 34 (rotation), an upper bound on the factor that is needed, because that
    trajectory has errors of its own. KITTI's poses are too coarse on these lengths to judge it. No other sensor was looked at."""

    COV_SCALE = 32.0, 34.0            # what pose_covariance multiplies the variances of position and rotation by

    def __init__(self, voxel_src=1.5, voxel_merge=0.5, max_dist=1.0, first_max_dist=2.0, deskew=0.0,
                 lmap=None, window=None, min_share=0.49, covariance=False, hold_weak=False, src_central=False):
        self.covariance, self.cov, self.step_cov, self.src_central = covariance, [], [], src_central
        self.voxel_src, self.voxel_merge = voxel_src, voxel_merge
        self.hold_weak = hold_weak
        self.max_dist, self.first_max_dist, self.deskew = max_dist, first_max_dist, deskew
        self.window, self.patience, self.delta, self.iters = window, 3, np.eye(4), []
        self.last_t, self.span = None, None                          # time of the last scan, and how long the motion delta took
        self._begin(lmap, min_share)
        self.blind = False                                           # whether the last scan stayed out of the map

    def _register(self, src, T, dists, keep=None):
        for d in dists:
            T, info = scan_to_map(src, self.lmap, T, d, keep=keep)
        return T, info

    def step(self, P, s=None, src=None, t=None):
        """P: one scan (N, 3) in the sensor frame; s: sweep fraction of each point (needed only to de-skew); src:
        registration points chosen elsewhere (LOAM-style features) instead of the voxel subsample. t: when the scan was
        taken, in any unit, since only ratios of differences are used; it has to be later than the one before. With t,
        s counts in intervals from the scan before to this one. A motion is scaled only between scans that both had a time."""
        if t is not None and not (np.isfinite(t) and (self.last_t is None or t > self.last_t)):
            raise ValueError(f"the time of the scan is {t}, the one before {self.last_t}: times have to be finite and to increase")
        gap = None if t is None or self.last_t is None else t - self.last_t
        motion = self.delta if gap is None or self.span is None or gap == self.span else exp_se3(gap / self.span * log_se3(self.delta))
        if self.deskew and self.poses:
            P = deskew_cv(P, s, motion, alpha=self.deskew)           # eq-deskew-cv, alpha = +1 or -1
        merge = P[keep_first_per_voxel(P, self.voxel_merge)]
        if src is None:
            src = self._source(merge)
        share, weak = 1.0, np.zeros((0, 6))                          # the first scan is the map
        if not self.poses:
            T = np.eye(4)
        else:
            T0 = self.poses[-1] @ motion                             # eq-cv-predict
            md = self.first_max_dist if len(self.poses) == self.start + 1 else self.max_dist
            wide = 5 * md, 2 * md, md                                # coarse to fine
            dists = wide if self.blind else (md,)                    # a prediction made blind may be metres off
            T, info = self._register(src, T0, dists)
            if not self.blind and info["share"] < 0.9 * self.share[-1]:
                again = self._register(src, T0, wide)                # a first motion or the start of a turn, which the prediction did not know of
                if again[1]["share"] > info["share"] + 0.02:
                    T, info, dists = *again, wide
            if info["stopped"] != "too_few_pairs":
                weak, keep = weak_directions(info["H"], transform(T, src), T[:3, 3], self.lmap, md)
                if len(weak) and self.hold_weak:                     # once more: along what the scan does not hold, the prediction stands
                    T, info = self._register(src, T0, dists, keep)
            self.iters.append(info["iterations"])
            share, registered = info["share"], info["stopped"] != "too_few_pairs"
            last = self.delta
            belongs = self._belongs(share)
            if not registered:
                T = T0
            elif belongs and not self.blind:                         # from a blind pose to T is a correction, not a motion
                self.delta = np.linalg.inv(self.poses[-1]) @ T
            self.blind = not belongs
            if self.delta is not last:                               # a motion was measured: from the scan before to this one
                self.span = gap
        if self.covariance:
            self._uncertain(T, src, md if self.poses and registered else None, weak)
        self._finish(T, merge, share, weak)
        self.last_t = t
        self.blind = self.blind and self.start < len(self.poses) - 1  # a map that begins with this scan has it in its place
        return T


    def _uncertain(self, T, src, max_dist, weak):
        """Before the scan joins the map: the covariance of its step, and of its pose, the steps carried along the path. max_dist None: the scan was
        not registered, or there was no pose before it."""
        step = None if max_dist is None else registration_covariance(src, T, self.lmap, max_dist)
        if not self.poses:
            step, cov = np.zeros((6, 6)), FLOOR
        else:
            step = UNSEEN if step is None else step + weak.T @ weak          # weak are scaled to move the points by 1 m: 1 m^2 of that
            cov = carry_covariance(self.cov[-1], T[:3, 3] - self.poses[-1][:3, 3]) + step
        self.step_cov.append(step)
        self.cov.append(cov)

    def pose_covariance(self, k=-1):
        """Covariance (6, 6) of pose k in the order and frames of nav_msgs/Odometry: position, then rotation about the axes of the odometry's frame. It
        holds what has gathered since the first pose and needs covariance=True. step_cov[k] is what scan k added, without COV_SCALE:
        pose.carry_covariance carries steps over any stretch."""
        return _scaled(self.cov[k], self.COV_SCALE)

    def twist(self, dt):
        """(twist (6,), its covariance (6, 6)) over the last step, which took dt s: linear then angular velocity in the frame of the newest pose, from
        the two poses and from what the step added to the covariance. (None, None) before the second pose; it needs covariance=True."""
        if len(self.poses) < 2:
            return None, None
        a, b = self.poses[-2], self.poses[-1]
        R = b[:3, :3]
        B = np.kron(np.eye(2), R.T) / dt
        twist = np.r_[R.T @ (b[:3, 3] - a[:3, 3]), log_so3(a[:3, :3].T @ R)] / dt
        return twist, B @ _scaled(self.step_cov[-1], self.COV_SCALE) @ B.T


# ---------- LOAM-style features ----------

def ring_segments(P):
    """Index of the ring segment of every point of a KITTI scan: the files store each ring as one run of increasing
    azimuth, so a new segment starts wherever the azimuth wraps from +180 to -180 deg."""
    az = np.arctan2(P[:, 1], P[:, 0])
    return np.r_[0, np.cumsum(np.diff(az) < -np.pi)]


def loam_curvature(P, half=5):
    """eq-loam-c (Zhang and Singh 2014, eq. 1): c_i = |sum_{j in S} (X_i - X_j)| / (|S| |X_i|) over the `half`
    neighbours on each side along the same ring; NaN where S would leave the ring segment."""
    seg = ring_segments(P)
    cs = np.vstack([np.zeros((1, 3)), np.cumsum(P, axis=0)])
    i = np.arange(half, len(P) - half)
    S = cs[i + half + 1] - cs[i - half] - P[i]                    # sum of the 2 half neighbours
    c = np.full(len(P), np.nan)
    c[i] = np.linalg.norm(2 * half * P[i] - S, axis=1) / (2 * half * np.linalg.norm(P[i], axis=1))
    c[i[seg[i - half] != seg[i + half]]] = np.nan
    return c


def loam_planar(P, n, sectors=4, half=5):
    """About n planar points: the smallest-curvature points of each of `sectors` equal parts of every ring segment
    (LOAM, Sec. V-A: subregions, smallest c first). The occlusion and beam-parallel tests of LOAM are not applied."""
    c = loam_curvature(P, half)
    seg = ring_segments(P)
    pos = np.arange(len(P)) - np.searchsorted(seg, seg)          # position inside the segment
    size = np.bincount(seg)[seg]
    sec = seg * sectors + np.minimum(pos * sectors // size, sectors - 1)
    ok = np.nonzero(np.isfinite(c))[0]
    order = ok[np.lexsort((c[ok], sec[ok]))]
    ss = sec[order]
    start = np.r_[True, ss[1:] != ss[:-1]]
    rank = np.arange(len(order)) - np.maximum.accumulate(np.where(start, np.arange(len(order)), 0))
    per = int(np.ceil(n / len(np.unique(ss))))
    return np.sort(order[rank < per])


# ---------- LiDAR-inertial: an error-state iterated Kalman filter after FAST-LIO2 ----------
# State x = (R, p, v, bg, ba) with R = R_WI, p, v in the world frame; error state dx (15) with the rotation error on
# the right, R = R_hat Exp(dtheta). Gravity and the LiDAR's place on the IMU are known here (FAST-LIO2 estimates both).

def imu_propagate(x, P, w_m, a_m, dt, Q, g):
    """One IMU step of eq-lio-prop: the mean by eq-lio-kin (FAST-LIO2 eq. 2 without the extrinsic), the error-state
    covariance by F P F^T + G Q G^T. x = (R, p, v, bg, ba); Q (12, 12): per-step variances of gyro noise, accel
    noise (both sigma_d^2), gyro walk and accel walk."""
    R, p, v, bg, ba = x
    w, a = w_m - bg, a_m - ba
    acc = R @ a + g
    Ra, Jr = R @ hat(a), jr_so3(w * dt) * dt
    F = np.eye(15)
    F[0:3, 0:3] = exp_so3(-w * dt)
    F[0:3, 9:12] = -Jr
    F[3:6, 0:3], F[3:6, 6:9], F[3:6, 12:15] = -0.5 * Ra * dt * dt, np.eye(3) * dt, -0.5 * R * dt * dt
    F[6:9, 0:3], F[6:9, 12:15] = -Ra * dt, -R * dt
    G = np.zeros((15, 12))
    G[0:3, 0:3], G[3:6, 3:6], G[6:9, 3:6] = -Jr, -0.5 * R * dt * dt, -R * dt
    G[9:12, 6:9], G[12:15, 9:12] = np.eye(3), np.eye(3)
    x_new = (R @ exp_so3(w * dt), p + v * dt + 0.5 * acc * dt * dt, v + acc * dt, bg, ba)
    return x_new, F @ P @ F.T + G @ Q @ G.T


def boxplus(x, dx):
    R, p, v, bg, ba = x
    return (R @ exp_so3(dx[0:3]), p + dx[3:6], v + dx[6:9], bg + dx[9:12], ba + dx[12:15])


def boxminus(x, y):
    """x [-] y, the 15-vector dx with x = y [+] dx."""
    return np.r_[log_so3(y[0].T @ x[0]), x[1] - y[1], x[2] - y[2], x[3] - y[3], x[4] - y[4]]


def iekf_update(x_pred, P_pred, residuals, max_iter=10, tol=1e-6):
    """eq-iekf: the iterated update of FAST-LIO2 (Xu et al. 2022, eq. 14) for an error state on the right.
    residuals(x) returns z (m,), the Jacobian Hx (m, 15) of the residual with respect to dx at x, and the
    measurement variance R (scalar or (m,)). Each iteration solves the MAP problem eq-iekf-map linearised at x:
        K = (H^T R^-1 H + P^-1)^-1 H^T R^-1,  P = J^-1 P_pred J^-T,
        x <- x [+] (-K z - (I - K H) J^-1 (x [-] x_pred)).
    Returns x, the posterior covariance (I - K H) P, and the iteration count."""
    x = x_pred
    for it in range(1, max_iter + 1):
        z, Hx, Rm = residuals(x)
        e = boxminus(x, x_pred)
        Jinv = np.eye(15)
        Jinv[0:3, 0:3] = jr_so3(e[0:3])           # J^-1: J = d(x [-] x_pred)/d(dx) has Jr^-1(e_theta) on the rotation
        Pk = Jinv @ P_pred @ Jinv.T
        Ri = 1.0 / np.broadcast_to(Rm, z.shape)
        HtRi = Hx.T * Ri
        S = HtRi @ Hx + np.linalg.inv(Pk)
        K = np.linalg.solve(S, HtRi)
        dx = -K @ z - (np.eye(15) - K @ Hx) @ (Jinv @ e)
        x = boxplus(x, dx)
        if np.linalg.norm(dx) < tol:
            break
    return x, (np.eye(15) - K @ Hx) @ Pk, it


def p2pl_rows(Pw, Ps, R, lmap, max_dist, k=5):
    """Point-to-plane residuals of scan points Ps (sensor frame; Pw = R Ps + p in the world) against the local map,
    and their Jacobian with respect to the error state (dtheta on the right, dp): d r / d dtheta = -n^T R [p_s]x,
    d r / d dp = n^T. Returns z, H (m, 15) and the Geman-McClure weights."""
    d, j = (lmap._grid() or lmap.tree).query(Pw, k, distance_upper_bound=max_dist)
    ok = np.nonzero(np.isfinite(d[:, -1]))[0]
    N, C, planar = plane_fit(lmap.P[j[ok]])
    ok, N, C = ok[planar], N[planar], C[planar]
    z = np.einsum("ij,ij->i", N, Pw[ok] - C)
    H = np.zeros((len(z), 15))
    H[:, 0:3] = np.cross(Ps[ok], N @ R)         # -n^T R [p_s]x = (p_s x R^T n)^T, one row per point
    H[:, 3:6] = N
    return z, H, gm_weight(z, max_dist / 3)


class LIO(_ScanToMap):
    """LiDAR-inertial odometry after FAST-LIO2: IMU propagation between scans (eq-lio-prop) and the iterated update
    eq-iekf against the same local map as Odometry. T_IMU_LIDAR maps the LiDAR's points into the IMU's frame; none means that the two are one.
    State, poses and map are the IMU's: the world is its frame at the first scan, gravity g is given there, and the LiDAR's pose is poses[k] @ T_IMU_LIDAR.
    A wrong one is not noticed. sigma: standard deviation of one point-to-plane residual (m).
    src_central: as in Odometry; no run with an IMU has judged it.
    share, weak and lost are Odometry's. A low share keeps no scan out of the map here: the IMU puts it in its place, and after a gap it shows new ground.
    A scan changes the state only along what it holds. Along what is weak, and in everything if fewer than six points match, the pose rests on the IMU and P
    grows as it should; there the state is good for as long as the IMU is (chapter 26, sec-lidar-lost).
    imu_range: (gyro in rad/s, acc in m/s^2), what the sensor can measure or, if that is less, what the vehicle can do. With it every sample is
    checked (sensors.imu.ImuCheck). At the end of the range and at a jump the last good sample is held on, and while an axis is stuck or out of range
    that sensor gets the noise ImuCheck.BLIND, so that the scans decide. imu_faults lists what was found, with the time since the first scan.
    Without it nothing is checked. An IMU made up without noise counts as stuck."""

    def __init__(self, g, Q, P0, v0=np.zeros(3), sigma=0.05, voxel_src=1.5, voxel_merge=0.5, max_dist=1.0,
                 first_max_dist=2.0, lmap=None, min_share=0.49, T_IMU_LIDAR=None, imu_range=None, src_central=False):
        fault = T_IMU_LIDAR is not None and (rigid_fault(T_IMU_LIDAR) if np.isfinite(T_IMU_LIDAR).all() else "not finite")
        if fault:
            raise ValueError(f"T_IMU_LIDAR is not a rigid transform: {fault}")
        self.T_IMU_LIDAR, self.src_central = T_IMU_LIDAR, src_central
        self.g, self.Q, self.sigma = np.asarray(g, float), Q, sigma
        self.x = (np.eye(3), np.zeros(3), np.asarray(v0, float), np.zeros(3), np.zeros(3))
        self.P = P0.copy()
        self.voxel_src, self.voxel_merge, self.max_dist, self.first_max_dist = voxel_src, voxel_merge, max_dist, first_max_dist
        self.iters, self.states, self._rate = [], [], None
        self.imu_faults, self._watch, self._t, self._good = [], None if imu_range is None else ImuCheck(*imu_range), 0.0, None
        self._hid = set()                                            # the sensors that had a stuck axis or one out of range since the scan before
        self._begin(lmap, min_share)

    def odometry(self):
        """(covariance (6, 6) of the newest pose, twist (6,), its covariance (6, 6)) as nav_msgs/Odometry has them: the pose's in the world, the twist,
        linear then angular, in the IMU's frame. From P, the filter's own, which no real recording has judged. The twist is None before the second
        scan; its rate is the last IMU sample less the gyroscope's bias."""
        R, _, v, bg, _ = self.x
        pose, v_body, v_cov = odometry_covariance(R, v, self.P)
        if self._rate is None:
            return pose, None, None
        w, noise = self._rate
        cov = np.zeros((6, 6))
        cov[:3, :3], cov[3:, 3:] = v_cov, noise + self.P[9:12, 9:12]
        return pose, np.r_[v_body, w - bg], cov

    def _checked(self, w, a, d, Q):
        """One sample as the filter should take it, and its Q: see imu_range."""
        faults, blind = self._watch.step(self._t, w, a), self._watch.blind()
        self._t += d
        self.imu_faults += faults
        if self._good and (self._watch.out() or any(f.kind == "jump" for f in faults)):
            w, a = self._good
        else:
            self._good = w, a
        for s in (0, 1):
            if blind[s]:
                Q[3 * s:3 * s + 3, 3 * s:3 * s + 3] += ImuCheck.BLIND[s]**2 / d * np.eye(3)
                self._hid.add(("gyro", "acc")[s])
        return w, a, Q

    def health(self):
        """As of Odometry, and weak too when the IMU had a stuck axis or one out of range since the scan before (with imu_range only)."""
        h = super().health()
        if not self._hid:
            return h
        return Health("lost" if h.state == "lost" else "weak", h.piece, "; ".join([h.why] * bool(h.why) + [f"the {s} has a stuck or saturated axis" for s in sorted(self._hid)]))

    def step(self, P, gyro=None, acc=None, dt=None):
        """P: scan (N, 3) in the LiDAR's frame; gyro, acc (n, 3): IMU samples since the previous scan; dt: how long each is held, s, one number or
        n of them. They have to add up to the time between the scans. Q holds for the median dt; for a longer sample the white noise falls and the walk grows."""
        if self.T_IMU_LIDAR is not None:
            P = transform(self.T_IMU_LIDAR, P)
        merge = P[keep_first_per_voxel(P, self.voxel_merge)]
        src = self._source(merge)
        n, weak, last = len(src), np.zeros((0, 6)), None                         # the first scan is the map
        if self.poses:
            n = len(gyro)
            if len(acc) != n or np.shape(dt) not in ((), (n,)):
                raise ValueError(f"{n} samples of the gyro, {len(acc)} of the accelerometer and dt of shape {np.shape(dt)}")
            if not (np.isfinite(gyro).all() and np.isfinite(acc).all()):
                raise ValueError("the IMU samples hold a NaN or an infinite value")
            self._hid.clear()
            held = np.broadcast_to(dt, n).astype(float)
            if not (held > 0).all():
                raise ValueError("every dt has to be above 0")
            for w, a, d in zip(gyro, acc, held):
                k = np.repeat([1, d / np.median(held)], 6) / np.sqrt(d / np.median(held))
                Q = self.Q * np.outer(k, k)
                if self._watch:
                    w, a, Q = self._checked(w, a, d, Q)
                self.x, self.P = imu_propagate(self.x, self.P, w, a, d, Q, self.g)
                self._rate = w, Q[:3, :3]
            md = self.first_max_dist if len(self.poses) == self.start + 1 else self.max_dist

            keep = None

            def residuals(x):
                nonlocal n, last
                Pw = src @ x[0].T + x[1]
                z, H, wgt = p2pl_rows(Pw, src, x[0], self.lmap, md)
                J = np.hstack([H[:, 3:6], H[:, :3] @ x[0].T])         # H for (rho, phi) as in scan_to_map: phi = R dtheta
                n, last = len(z), (J, wgt, Pw, x[1])
                if keep is not None:
                    J = J @ keep
                    H[:, 3:6], H[:, :3] = J[:, :3], J[:, 3:] @ x[0]
                return z, H, self.sigma ** 2 / wgt
            x, cov, it = iekf_update(self.x, self.P, residuals)
            if n >= 6:                                               # judged at the end: from afar the planes ahead have large residuals and hardly any weight
                J, wgt, Pw, o = last
                weak, keep = weak_directions(J.T @ (wgt[:, None] * J), Pw, o, self.lmap, md)
                if len(weak):                                        # once more, and the scan has no say there
                    x, cov, it = iekf_update(self.x, self.P, residuals)
            if n >= 6:                                               # fewer match by chance
                self.x, self.P = x, cov
            self.iters.append(it)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.x[0], self.x[1]
        self.states.append(self.x)
        return self._finish(T, merge, n / max(len(src), 1) if n >= 6 or not self.poses else 0.0, weak)


def synthetic_imu(t, T_WB, n_sub, g, dens, rng):
    """IMU samples a body following the poses T_WB (at times t) would measure: C2 splines through the poses (scipy
    CubicSpline on positions, RotationSpline on rotations), gyro = body rate, accel = R^T (a_W - g), plus chapter 18's
    noise model: white noise sigma / sqrt(dt) and bias random walks sigma * sqrt(dt), true biases starting at zero.
    n_sub samples per frame interval, at the start of each sub-interval. dens = (gyro, accel, gyro walk, accel walk)
    continuous densities. Returns sample times, gyro, accel (each (len(t) - 1, n_sub, ...)) and the true biases."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline
    from ..sensors.imu import walk_discrete, white_discrete
    ps, rs = CubicSpline(t, T_WB[:, :3, 3]), RotationSpline(t, Rotation.from_matrix(T_WB[:, :3, :3]))
    ts = t[:-1, None] + (t[1:] - t[:-1])[:, None] * np.arange(n_sub)[None, :] / n_sub
    dt = (t[1:] - t[:-1])[:, None] / n_sub * np.ones((1, n_sub))
    f = ts.ravel()
    R = rs(f).as_matrix()
    w = rs(f, 1)                                                  # body-frame rate (scipy's convention, checked)
    a = np.einsum("nji,nj->ni", R, ps(f, 2) - g)
    d = dt.ravel()[:, None]
    bg = np.cumsum(rng.normal(size=w.shape) * walk_discrete(dens[2], d), axis=0)
    ba = np.cumsum(rng.normal(size=a.shape) * walk_discrete(dens[3], d), axis=0)
    w = w + bg + rng.normal(size=w.shape) * white_discrete(dens[0], d)
    a = a + ba + rng.normal(size=a.shape) * white_discrete(dens[1], d)
    sh = ts.shape + (3,)
    return ts, w.reshape(sh), a.reshape(sh), dt, bg.reshape(sh), ba.reshape(sh)
