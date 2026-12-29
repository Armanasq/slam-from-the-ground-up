"""Point cloud registration (chapter 24): point-to-point, point-to-plane and generalised ICP, NDT, the degeneracy
measure from the point-to-plane Hessian, and constant-velocity de-skewing of a spinning-LiDAR scan.

Conventions: registration returns T = T_target_source, so that target ~ T @ source (p_A = T_AB p_B, chapter 01).
Updates are xi = (rho, phi) applied on the left as T <- (Exp(phi), rho) T. At xi = 0 this has the same Jacobian as
the SE(3) exponential, so Gauss-Newton converges to the same point; it avoids needing chapter 03's SE(3) maps.
"""
import functools

import numpy as np
from scipy.spatial import cKDTree
from .. import _native
from ..core.pose import hat, inv_T, make_T, rotation_angle, rotvec_to_R, transform, umeyama
from ..core.types import one_of


# ---------- clouds ----------

def voxel_downsample(P, size):
    """Centroid of the points in each occupied voxel of edge `size` (m)."""
    kernel = _native.load("lidar") if np.ndim(size) == 0 and P.dtype == float and P.shape[1:] == (3,) else None
    mean = kernel and kernel.voxel_means(P, size)
    if mean is not None:
        return mean
    key = np.floor(P / size).astype(np.int64)
    low = key.min(0, initial=0)
    x, y, z = (int(n) + 1 for n in key.max(0, initial=0) - low.astype(object))
    if x * y * z < 2 ** 63:                                    # one number per voxel, in the order of the rows: sorted much faster than rows
        key = ((key[:, 0] - low[0]) * y + key[:, 1] - low[1]) * z + key[:, 2] - low[2]
    _, inv, cnt = np.unique(key, axis=None if key.ndim == 1 else 0, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(inv.ravel(), c, len(cnt)) for c in P.T], 1) / cnt[:, None]


class Tree(cKDTree):
    """SciPy's k-d tree, with the same answers and everything else it can do. For points in space `query` runs compiled (tree.cpp):
    the same distances to the last bit and the same points; of several at the same squared distance it takes the lower index first,
    where SciPy takes whichever it meets first."""
    _made = None

    def twin(self):
        """The compiled tree over the same points, built when it is first needed. None: switched off, not built, or not 3D."""
        kernel = _native.load("tree")
        if kernel is None or self.m != 3:
            return None
        if self._made is None:
            self._made = kernel.Tree(self.data)
        return self._made

    def query(self, x, k=1, eps=0.0, p=2.0, distance_upper_bound=np.inf, workers=1):
        ours = np.ndim(k) == 0 and k >= 1 and eps == 0 and p == 2 and workers == 1 and np.ndim(x) == 2
        twin = self.twin() if ours else None
        return twin.query(x, k, distance_upper_bound) if twin else super().query(x, k, eps, p, distance_upper_bound, workers)


def local_covariances(P, k=20, tree=None):
    """Covariance of each point's k nearest neighbours (itself included), (N, 3, 3). tree: a k-d tree over P."""
    tree = tree if tree is not None else Tree(P)
    twin = tree.twin() if isinstance(tree, Tree) and 1 <= k <= len(P) and np.array_equal(tree.data, P) else None
    if twin:
        return twin.covariances(k)
    _, idx = tree.query(P, k)
    nb = P[idx] - P[idx].mean(1, keepdims=True)
    return np.einsum("nki,nkj->nij", nb, nb) / k


class Cloud:
    """A point cloud with what the methods need: k-d tree, PCA normals and plane covariances (Segal et al. 2009)."""

    def __init__(self, P, k=20, eps=1e-3):
        self.P = np.asarray(P, float)
        self.tree = Tree(self.P)
        S, kernel = local_covariances(self.P, k, self.tree), _native.load("tree")
        _, V = kernel and kernel.eigh(S) or np.linalg.eigh(S)
        self.N = V[:, :, 0]                                    # eigenvector of the smallest eigenvalue
        self._V, self._eps = V, eps

    @functools.cached_property
    def C(self):
        """eq-gicp-cov: diag(eps, 1, 1) in the PCA frame, made when GICP first asks."""
        return np.einsum("nij,j,nkj->nik", self._V, [self._eps, 1.0, 1.0], self._V)


# ---------- the two steps of ICP ----------

def associate(P, tree, max_dist):
    """eq-nn: index pairs (i, j): target point j is the nearest to P[i], kept if closer than max_dist."""
    d, j = tree.query(P, distance_upper_bound=max_dist)
    i = np.nonzero(np.isfinite(d))[0]
    return i, j[i]


def point_to_plane_step(P, Q, N):
    """eq-p2pl-gn: one Gauss-Newton step for sum_i (n_i . (p_i - q_i))^2, where p_i is already moved by the current
    guess. Returns the update xi = (rho, phi) and the Hessian H = J^T J."""
    r = np.einsum("ij,ij->i", N, P - Q)          # eq-p2pl
    J = np.hstack([N, np.cross(P, N)])           # eq-p2pl-jac: d r / d(rho, phi) = (n, p x n)
    H = J.T @ J
    return -np.linalg.solve(H, J.T @ r), H


def information_step(P, Mu, M, w=None):
    """Gauss-Newton step for sum_i w_i (p_i - mu_i)^T M_i (p_i - mu_i): GICP (M from two covariances) and NDT
    (M = cell information). eq-info-gn."""
    w = np.ones(len(P)) if w is None else w
    A = np.zeros((len(P), 3, 6))
    A[:, :, :3] = np.eye(3)
    A[:, 0, 4], A[:, 0, 5], A[:, 1, 3] = P[:, 2], -P[:, 1], -P[:, 2]     # -hat(p) in columns 3..5
    A[:, 1, 5], A[:, 2, 3], A[:, 2, 4] = P[:, 0], P[:, 1], -P[:, 0]
    MA = M @ A
    H = np.einsum("n,nki,nkj->ij", w, A, MA)
    g = np.einsum("n,nki,nk->i", w, MA, P - Mu)
    return -np.linalg.solve(H, g), H


def apply_update(xi, T):
    return make_T(rotvec_to_R(xi[3:]), xi[:3]) @ T


# ---------- NDT ----------

class NDTMap:
    """Target as a grid of normal distributions (Biber and Strasser 2003; 3D form after Magnusson 2009): cells of
    edge `cell` with at least `min_pts` points keep a mean and an information matrix. Covariance eigenvalues are
    floored at `floor` times the largest, so flat cells stay invertible."""

    def __init__(self, P, cell=2.0, min_pts=6, floor=0.01):
        key = np.floor(P / cell).astype(np.int64)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        s1 = np.zeros((len(cnt), 3))
        s2 = np.zeros((len(cnt), 3, 3))
        np.add.at(s1, inv, P)
        np.add.at(s2, inv, np.einsum("ni,nj->nij", P, P))
        ok = cnt >= min_pts
        n = cnt[ok][:, None, None]
        mu = s1[ok] / cnt[ok][:, None]
        S = (s2[ok] - n * np.einsum("ni,nj->nij", mu, mu)) / (n - 1)
        lam, V = np.linalg.eigh(S)
        lam = np.maximum(lam, floor * lam[:, -1:])
        self.mu, self.cell = mu, cell
        self.info = np.einsum("nij,nj,nkj->nik", V, 1.0 / lam, V)
        self.tree = Tree(mu)


def ndt_score(P, ndt, k=3):
    """The NDT score -sum exp(-m/2) over the same point-cell pairs as ndt_step (lower is better)."""
    d, j = ndt.tree.query(P, k, distance_upper_bound=ndt.cell)
    i, c = np.nonzero(np.isfinite(d))
    q = P[i] - ndt.mu[j[i, c]]
    return -np.exp(-np.einsum("ni,nij,nj->n", q, ndt.info[j[i, c]], q) / 2).sum()


def ndt_step(P, ndt, k=3):
    """One reweighted Gauss-Newton step on the NDT score -sum exp(-m/2), m = (p - mu)^T Sigma^-1 (p - mu), over the
    k nearest cell means within one cell edge. Weights exp(-m/2) give the same stationary points as the score
    (eq-ndt-irls)."""
    d, j = ndt.tree.query(P, k, distance_upper_bound=ndt.cell)
    i, c = np.nonzero(np.isfinite(d))
    j = j[i, c]
    kernel = _native.load("registration")
    if kernel:
        H, g = kernel.ndt(P, ndt.mu, ndt.info, i, j)
        return -np.linalg.solve(H, g), H, len(i)
    q = P[i] - ndt.mu[j]
    m = np.einsum("ni,nij,nj->n", q, ndt.info[j], q)
    xi, H = information_step(P[i], ndt.mu[j], ndt.info[j], np.exp(-m / 2))
    return xi, H, len(i)


# ---------- the drivers ----------

METHODS = ("point_to_point", "point_to_plane", "gicp", "ndt")


_CUDA_FROM = 3500                 # scan points from which the GPU is over 1.5 times faster even for GICP over 60 steps, its worst case (KITTI 00)


def _on_card(src, tgt, method, max_dist):
    """The scan and the target on the GPU, where sums(T) does the search and the sums of a step; None: the processor does the work."""
    what = {"point_to_plane": "N", "gicp": "C", "ndt": "info"}.get(method)
    gpu = _native.cuda("registration") if what and len(src.P) >= _CUDA_FROM else None
    twin = tgt.tree.twin() if gpu and isinstance(tgt.tree, Tree) else None
    return twin and gpu.Match(method, src.P, src.C if method == "gicp" else None, twin, getattr(tgt, what), tgt.cell if method == "ndt" else max_dist)


def _plane_twin(tgt):
    """The compiled tree of a target whose points it holds: its `pairs` does the search and the Jacobian of a point-to-plane step."""
    tree = getattr(tgt, "tree", None)
    twin = tree.twin() if isinstance(tree, Tree) else None
    return twin if twin and len(tgt.N) == len(tgt.P) and np.array_equal(tree.data, tgt.P) else None


def register(src, tgt, T0=None, method="point_to_plane", max_dist=2.0, max_iter=60, tol=1e-6, history=None):
    """Align src (a Cloud) to tgt (a Cloud, or an NDTMap for method 'ndt'). Returns T_tgt_src and a dict: iterations,
    inliers, H (the last Hessian), stopped ("tol": the update fell below tol, in m and rad; "max_iter"; "too_few_pairs", or
    pairs that cannot fix a pose, such as those of a perfect floor: T is T0 itself) and weakest, from weakest_direction about the scan's
    middle: in a corridor every point is an inlier and the pose still slides along it.
    Point-to-point has no H here, so weakest is None."""
    one_of("method", method, ("point_to_point", "point_to_plane", "gicp", "ndt"))
    T = np.eye(4) if T0 is None else T0.copy()
    H, n, it, stopped = None, 0, 0, "max_iter"
    card = _on_card(src, tgt, method, max_dist)
    twin = _plane_twin(tgt) if method == "point_to_plane" else None
    at = T
    try:
        for it in range(1, max_iter + 1):
            at, sums = T, card and card.sums(T)
            if sums is None:                                           # also when a matrix has no inverse on the card
                card, P = None, None if twin else transform(T, src.P)
            if history is not None:
                history.append(T.copy())
            if card:
                H, g, n = sums
                if n < (1 if method == "ndt" else 6):
                    H, stopped = None, "too_few_pairs"
                    break
                xi = -np.linalg.solve(H, g)
                T = apply_update(xi, T)
            elif method == "ndt":
                xi, H, n = ndt_step(P, tgt)
                T = apply_update(xi, T)
            elif twin:
                N, D, J, n = twin.pairs(src.P @ T[:3, :3].T, T[:3, 3], tgt.N, max_dist)
                if n < 6:
                    H, stopped = None, "too_few_pairs"
                    break
                J, r = J[:n], np.einsum("ij,ij->i", N[:n], D[:n])      # the rest of point_to_plane_step
                H = J.T @ J
                xi = -np.linalg.solve(H, J.T @ r)
                T = apply_update(xi, T)
            else:
                i, j = associate(P, tgt.tree, max_dist)
                n = len(i)
                if n < 6:
                    H, stopped = None, "too_few_pairs"
                    break
                if method == "point_to_point":
                    _, R, t = umeyama(P[i], tgt.P[j], with_scale=False) # eq-umeyama, chapter 02
                    xi = np.r_[t, rotation_angle(R)]
                    T = make_T(R, t) @ T
                elif method == "point_to_plane":
                    xi, H = point_to_plane_step(P[i], tgt.P[j], tgt.N[j])
                    T = apply_update(xi, T)
                else:                                                    # gicp
                    R = T[:3, :3]
                    kernel = _native.load("registration")
                    sums = kernel and kernel.gicp(P, src.C, R, tgt.P, tgt.C, i, j)
                    if sums:
                        H, xi = sums[0], -np.linalg.solve(*sums)
                    else:
                        M = np.linalg.inv(tgt.C[j] + R @ src.C[i] @ R.T)   # eq-gicp
                        xi, H = information_step(P[i], tgt.P[j], M)
                    T = apply_update(xi, T)
            if np.linalg.norm(xi[:3]) < tol and np.linalg.norm(xi[3:]) < tol:
                stopped = "tol"
                break
    except np.linalg.LinAlgError:                                      # the pairs hold no pose: a perfect floor, too few points in the cells of an NDT
        H, n, stopped = None, 0, "too_few_pairs"
    if card or twin:
        P = transform(at, src.P)                                       # the scan as the last step saw it
    if stopped == "too_few_pairs":                                     # a step threw the scan off its target: forget it
        T = np.eye(4) if T0 is None else T0.copy()
    if history is not None:
        history.append(T.copy())
    return T, {"iterations": it, "inliers": n, "H": H, "stopped": stopped, "weakest": None if H is None else weakest_direction(H, P.mean(0))}


def point_to_plane_hessian(src, tgt, T, max_dist=2.0):
    """J^T J of the point-to-plane cost at T, and the number of pairs."""
    P = transform(T, src.P)
    i, j = associate(P, tgt.tree, max_dist)
    J = np.hstack([tgt.N[j], np.cross(P[i], tgt.N[j])])
    return J.T @ J, len(i)


def translation_information(H):
    """eq-schur: information about translation when rotation is left free, S = H_tt - H_tr H_rr^-1 H_rt.
    Returns its eigenvalues (ascending) and eigenvectors (columns)."""
    S = H[:3, :3] - H[:3, 3:] @ np.linalg.solve(H[3:, 3:], H[3:, :3])
    return np.linalg.eigh(S)


def weakest_direction(H, about=(0.0, 0.0, 0.0)):
    """The translation that the match holds least, with rotation left free: its information over that of the best held
    direction, and the unit vector. Near 0 the pose can slide along it; how near is too near depends on the job.
    about: the point whose translation is meant, in the frame of H. Take the middle of the scan. Seen from a point far
    away, a small rotation moves the scan as a translation does, and every direction looks free."""
    B = np.eye(6)
    B[:3, 3:] = hat(np.asarray(about, float))                  # rho = rho_c + c x phi, for the point c of the scan
    w, V = translation_information(B.T @ H @ B)
    return float(w[0] / w[2]), V[:, 0]


# ---------- evaluation helpers ----------

def kitti_velo_relative(T_cam, Tr, i, j):
    """eq-kitti-velo: T_{V_i V_j} = Tr^-1 T_{C0 Ci}^-1 T_{C0 Cj} Tr, which maps scan j's points into scan i."""
    return inv_T(Tr) @ inv_T(T_cam[i]) @ T_cam[j] @ Tr


def pose_error(T_est, T_ref):
    """Translation (m) and rotation (rad) of T_ref^-1 T_est."""
    E = inv_T(T_ref) @ T_est
    return float(np.linalg.norm(E[:3, 3])), float(rotation_angle(E[:3, :3]))


# ---------- scan skew ----------

def sweep_fraction(P, seam_deg=180.0, ccw=True):
    """Fraction of the sweep (0 to 1) at which each point was measured, from its azimuth, for a sensor whose sweep
    starts at azimuth seam_deg and turns counter-clockwise (ccw) or clockwise seen from above."""
    az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    return ((az - seam_deg) % 360.0 if ccw else (seam_deg - az) % 360.0) / 360.0


def deskew(P, s, v, w, alpha=1.0, s_ref=0.5, period=0.1):
    """eq-deskew: move each point, measured at sweep fraction s, into the sensor frame at s_ref, assuming constant
    body velocity v (m/s) and angular rate w (rad/s) in the sensor frame. alpha scales the motion: 0 leaves the
    scan as it is, 1 removes one sweep of constant-velocity skew, -1 adds one."""
    tau = alpha * (s - s_ref) * period
    th = np.linalg.norm(w)
    if th < 1e-12:
        return P + tau[:, None] * v
    k = w / th
    a = th * tau
    kxp = np.cross(k, P)
    Pr = P + np.sin(a)[:, None] * kxp + (1 - np.cos(a))[:, None] * np.cross(k, kxp)   # Rodrigues, per point
    return Pr + tau[:, None] * v
