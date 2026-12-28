"""Two-view geometry (chapter 09): the eight-point algorithm with Hartley's normalisation, RANSAC, the four
decompositions of E and the cheirality test, linear and midpoint triangulation, ORB-SLAM's H/F score, and PnP refined
by Gauss-Newton on SE(3).

Conventions (chapter 01 and slamfoundry.features): T_12 maps camera-2 coordinates into camera 1, X_1 = R X_2 + t, so the
epipolar constraint reads x_1^T E x_2 = 0 with E = [t]x R. x are normalised coordinates (N, 2) (pixels with K removed
and, for EuRoC, the distortion undone); u are pixels. OpenCV's findEssentialMat(p1, p2) solves p2^T E p1 = 0, so it is
called with the images swapped: findEssentialMat(x2, x1).

Solvers from five matches and from three known points, with their RANSAC, are in slamfoundry.minimal.
"""
import numpy as np
from ..core.pose import hat, make_T


def _h(x):
    return np.c_[x, np.ones(len(x))]


# ---------------------------------------------------------------- the eight-point algorithm

def hartley_T(x):
    """eq-hartley-T: the similarity that moves the centroid of (N, 2) points to the origin and scales their mean
    distance from it to sqrt(2) (Hartley 1997, sec. 5.1)."""
    c = x.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(x - c, axis=1))
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def design_matrix(x1, x2):
    """eq-eight-row: one row kron(x1~, x2~) per match, so that A vec(F) = 0 is x1~^T F x2~ = 0 (F row-major)."""
    h1, h2 = _h(x1), _h(x2)
    return (h1[:, :, None] * h2[:, None, :]).reshape(len(x1), 9)


def kappa(A):
    """Hartley's measure of conditioning: d1 / d8 for the eigenvalues d1 >= ... >= d9 of A^T A (his sec. 4)."""
    d = np.linalg.eigvalsh(A.T @ A)[::-1]
    return d[0] / d[7]


def eight_point(x1, x2, normalise=True, essential=False):
    """eq-eight-point: F (or E for normalised coordinates with essential=True) with x1~^T F x2~ = 0 from N >= 8
    matches. normalise applies hartley_T to each image first. The smallest singular value is set to zero (rank 2);
    for E the two others are then set equal (eq-e-project). Returned with unit Frobenius norm."""
    T1, T2 = (hartley_T(x1), hartley_T(x2)) if normalise else (np.eye(3), np.eye(3))
    y1, y2 = (_h(x1) @ T1.T)[:, :2], (_h(x2) @ T2.T)[:, :2]
    F = np.linalg.svd(design_matrix(y1, y2))[2][-1].reshape(3, 3)       # null vector of A
    F = T1.T @ F @ T2                                                    # undo the normalisation
    U, s, Vt = np.linalg.svd(F)
    s = np.array([1.0, 1.0, 0.0]) if essential else np.array([s[0], s[1], 0.0])
    F = U @ np.diag(s) @ Vt
    return F / np.linalg.norm(F)


def sampson(F, u1, u2):
    """First-order geometric (Sampson) distance, signed, in the units of u: r / sqrt(|(F u2)_12|^2 + |(F^T u1)_12|^2)."""
    h1, h2 = _h(u1), _h(u2)
    l1, l2 = h2 @ F.T, h1 @ F
    return (h1 * l1).sum(1) / np.sqrt(l1[:, 0] ** 2 + l1[:, 1] ** 2 + l2[:, 0] ** 2 + l2[:, 1] ** 2)


# ---------------------------------------------------------------- RANSAC

def ransac_iterations(w, s, p=0.99):
    """eq-ransac-k: samples needed so that, with probability p, at least one sample of s matches is all inliers when
    a fraction w of the matches are inliers (Fischler and Bolles 1981): k = log(1 - p) / log(1 - w^s)."""
    ws = w ** s
    if ws >= 1:
        return 1.0
    if ws <= 0:
        return np.inf
    return np.log(1 - p) / np.log1p(-ws)        # log1p: for w^s below 1e-16, 1 - w^s rounds to 1 and log gives 0


def ransac_essential(x1, x2, K, thr=1.0, p=0.999, max_iter=20000, rng=None, normalise=True, score=None):
    """E by the eight-point algorithm inside RANSAC. A match is an inlier when both of its epipolar distances
    (slamfoundry.features.epipolar_distance) are within thr pixels. The number of samples adapts to the best inlier
    ratio so far (eq-ransac-k); the final E is refitted to all inliers. score (optional) maps the per-match distances
    to a number to maximise in place of the inlier count. Returns E, inlier mask, samples drawn."""
    from .features import epipolar_distance
    rng = np.random.default_rng(0) if rng is None else rng
    Ki = np.linalg.inv(K)
    to_px = lambda E: Ki.T @ E @ Ki
    u1, u2 = x1 @ K[:2, :2].T + K[:2, 2], x2 @ K[:2, :2].T + K[:2, 2]
    n = len(x1)
    best, best_val, k, need = None, -np.inf, 0, max_iter
    while k < min(need, max_iter):
        k += 1
        idx = rng.choice(n, 8, replace=False)
        E = eight_point(x1[idx], x2[idx], normalise, essential=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            # a sample whose image-2 points repeat (two matches to one keypoint) can put the epipole on the repeated
            # point; that match's line is then 0/0, NaN, and NaN is never an inlier
            d = epipolar_distance(to_px(E), u1, u2)
        inl = d <= thr
        val = score(d) if score else inl.sum()
        if val > best_val:
            best, best_val, E_best = inl, val, E
            need = ransac_iterations(inl.mean(), 8, p)
    if best.sum() < 8:
        raise ValueError(f"RANSAC found {best.sum()} inliers in {k} samples; eight are needed for a refit")
    E = eight_point(x1[best], x2[best], normalise, essential=True)
    inl = epipolar_distance(to_px(E), u1, u2) <= thr
    if inl.sum() < best.sum():
        # the refit is kept only if it keeps the consensus: on KITTI stereo pairs the least-squares solution fits
        # the inliers to 0.12 px as a rank-2 matrix, and setting its singular values equal (eq-e-project) moved the
        # lines to 1.7 px (chapter 09 ledger)
        E, inl = E_best, best
    if inl.sum() < 8:
        raise ValueError(f"the refit to {best.sum()} inliers keeps {inl.sum()}: no consensus")
    return E, inl, k


# ---------------------------------------------------------------- from E to R, t

W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])                     # a rotation of +90 deg about z


def decompose_essential(E):
    """eq-e-decomp: the four (R, t) with E ~ [t]x R, |t| = 1: R in {U W V^T, U W^T V^T}, t = +-u3."""
    U, _, Vt = np.linalg.svd(E)
    U, Vt = U * np.linalg.det(U), Vt * np.linalg.det(Vt)                 # proper rotations; E is defined up to sign
    t = U[:, 2]
    return [(U @ W @ Vt, t), (U @ W @ Vt, -t), (U @ W.T @ Vt, t), (U @ W.T @ Vt, -t)]


def triangulate_linear(T12, x1, x2):
    """eq-tri-linear: points in camera 1 from normalised coordinates, by the null vector of the 4 x 4 DLT system
    of P1 = [I | 0] and P2 = [R^T | -R^T t] (camera 2 sees X_2 = R^T (X_1 - t))."""
    R, t = T12[:3, :3], T12[:3, 3]
    P1, P2 = np.eye(3, 4), np.c_[R.T, -R.T @ t]
    A = np.stack([x1[:, :1] * P1[2] - P1[0], x1[:, 1:] * P1[2] - P1[1],
                  x2[:, :1] * P2[2] - P2[0], x2[:, 1:] * P2[2] - P2[1]], 1)   # (N, 4, 4)
    X = np.linalg.svd(A)[2][:, -1]
    return X[:, :3] / X[:, 3:]


def triangulate_midpoint(T12, x1, x2):
    """eq-tri-mid: the midpoint of the shortest segment between the two rays, in camera 1. Ray 1: s1 d1 from the
    origin; ray 2: t + s2 R d2. [d1, -d2] (s1, s2) = t in least squares, solved by QR: the 2 x 2 normal equations
    square the condition number of nearly parallel rays and lost 5e-10 of the depth in tests/test_twoview.py."""
    R, t = T12[:3, :3], T12[:3, 3]
    d1, d2 = _h(x1), _h(x2) @ R.T
    Q, Rq = np.linalg.qr(np.stack([d1, -d2], 2))                          # (N, 3, 2), (N, 2, 2)
    s = np.linalg.solve(Rq, np.einsum("nji,j->ni", Q, t)[..., None])[..., 0]
    return 0.5 * (s[:, :1] * d1 + t + s[:, 1:] * d2)


def depths(T12, X1):
    """Depth of points (in camera 1) in camera 1 and in camera 2."""
    R, t = T12[:3, :3], T12[:3, 3]
    return X1[:, 2], ((X1 - t) @ R)[:, 2]


def relative_pose(E, x1, x2):
    """The cheirality test: of the four decompositions keep the one that puts most triangulated matches in front of
    both cameras. Returns T_12 (|t| = 1), the in-front mask, and the in-front counts of all four."""
    counts, masks = [], []
    for R, t in decompose_essential(E):
        T = make_T(R, t)
        z1, z2 = depths(T, triangulate_linear(T, x1, x2))
        masks.append((z1 > 0) & (z2 > 0))
        counts.append(int(masks[-1].sum()))
    i = int(np.argmax(counts))
    R, t = decompose_essential(E)[i]
    return make_T(R, t), masks[i], counts


def depth_sigma(z, b_perp, f, sigma_px):
    """eq-tri-sigma: first-order depth spread of a triangulated point at depth z, from two rays whose centres are
    b_perp apart across the ray, each pixel with noise sigma_px per axis: sqrt(2) z^2 sigma_px / (f b_perp)."""
    return np.sqrt(2) * z ** 2 * sigma_px / (f * b_perp)


# ---------------------------------------------------------------- homographies

def transfer_map(H, u):
    """Pixels (N, 2) moved by a homography: H u~, divided by its third coordinate."""
    p = _h(u) @ H.T
    return p[:, :2] / p[:, 2:]


def transfer_error(H, u1, u2):
    """Pixel distance between u1 and where H (u1~ ~ H u2~) puts u2."""
    return np.linalg.norm(u1 - transfer_map(H, u2), axis=1)


def ransac_homography(u1, u2, thr=np.sqrt(5.991), p=0.999, max_iter=20000, rng=None):
    """eq-h-dlt inside RANSAC: H with u1~ ~ H u2~ (eq-homography's order), from samples of four matches. A match is an
    inlier when the transfer error is within thr pixels in both images. H is then refitted to the inliers until they
    stop changing. Returns H, inlier mask, samples drawn."""
    from ..sensors.camera import homography
    rng = np.random.default_rng(0) if rng is None else rng

    def inliers(H):
        with np.errstate(all="ignore"):                       # three collinear points in a sample give a singular H
            try:
                return (transfer_error(H, u1, u2) <= thr) & (transfer_error(np.linalg.inv(H), u2, u1) <= thr)
            except np.linalg.LinAlgError:
                return np.zeros(len(u1), bool)
    best, k, need = np.zeros(len(u1), bool), 0, max_iter
    while k < min(need, max_iter):
        k += 1
        i = rng.choice(len(u1), 4, replace=False)
        with np.errstate(all="ignore"):
            inl = inliers(homography(u2[i], u1[i]))
        if inl.sum() > best.sum():
            best, need = inl, ransac_iterations(inl.mean(), 4, p)
    if best.sum() < 4:
        raise ValueError(f"RANSAC found {best.sum()} inliers in {k} samples; four are needed")
    for _ in range(10):
        H = homography(u2[best], u1[best])
        inl = inliers(H)
        if np.array_equal(inl, best):
            break
        best = inl
    return H, best, k


def decompose_homography(H, x2=None):
    """eq-h-planes, eq-h-pose: every (R, t/d, n) with H ~ R + (t/d) n^T, for H in normalised coordinates (K1^-1 H K2),
    X_1 = R X_2 + t and the plane n^T X_2 = d in camera 2. Four of them, in pairs (n, t) and (-n, -t). With the
    normalised inliers x2 given, only those with n^T x2~ > 0 for all of them (the plane in front of camera 2) are kept:
    two at most. A pure rotation returns one solution, with t/d = 0 and n = NaN."""
    H = H * np.sign(np.linalg.det(H)) / np.linalg.svd(H, compute_uv=False)[1]       # middle singular value 1, det > 0
    _, s, Vt = np.linalg.svd(H)
    if s[0] - s[2] < 1e-12:
        return [(H, np.zeros(3), np.full(3, np.nan))]
    a, c = np.sqrt(max(1 - s[2] ** 2, 0)), np.sqrt(max(s[0] ** 2 - 1, 0))
    out = []
    for sg in (1, -1):
        w = (a * Vt[0] + sg * c * Vt[2]) / np.hypot(a, c)      # with Vt[1], spans a plane that H maps without stretch
        n = np.cross(Vt[1], w)
        Hv, Hw = H @ Vt[1], H @ w
        R = np.stack([Hv, Hw, np.cross(Hv, Hw)], 1) @ np.stack([Vt[1], w, n], 1).T
        t = (H - R) @ n
        out += [(R, t, n), (R, -t, -n)]
    return out if x2 is None else [q for q in out if np.all(_h(x2) @ q[2] > 0)]


# ---------------------------------------------------------------- degeneracy: H against F, parallax

def orb_scores(H, F, u1, u2, sigma=1.0):
    """ORB-SLAM's model scores (ORB-SLAM3 TwoViewReconstruction.cc, CheckHomography and CheckFundamental) for
    H with u2 ~ H u1 and F with u1^T F u2 = 0, in pixels: each image adds Gamma - chi2 where chi2 is below its
    threshold (5.991 for H's transfer error, 3.841 for F's point-to-line distance; Gamma = 5.991 for both).
    Returns S_H, S_F and eq-rh R_H = S_H / (S_H + S_F)."""
    G = 5.991
    h1, h2 = _h(u1), _h(u2)
    p2 = h1 @ H.T
    p1 = h2 @ np.linalg.inv(H).T
    c2 = ((u2 - p2[:, :2] / p2[:, 2:]) ** 2).sum(1) / sigma ** 2
    c1 = ((u1 - p1[:, :2] / p1[:, 2:]) ** 2).sum(1) / sigma ** 2
    sH = np.where(c1 < G, G - c1, 0).sum() + np.where(c2 < G, G - c2, 0).sum()
    l1, l2 = h2 @ F.T, h1 @ F
    r = (h1 * l1).sum(1)
    e1 = r ** 2 / (l1[:, 0] ** 2 + l1[:, 1] ** 2) / sigma ** 2
    e2 = r ** 2 / (l2[:, 0] ** 2 + l2[:, 1] ** 2) / sigma ** 2
    sF = np.where(e1 < 3.841, G - e1, 0).sum() + np.where(e2 < 3.841, G - e2, 0).sum()
    return sH, sF, sH / (sH + sF)


def rh_pure_rotation(sigma_px, sigma=1.0, n=400000, rng=None):
    """eq-rh-rot: the R_H that ORB-SLAM's score gives a pure rotation when every match is exact up to Gaussian pixel
    noise sigma_px per axis in each image (Monte Carlo of the truncated chi-square sums; H is the true homography).
    Transfer error: difference of two noisy points, 2 axes of variance 2 sigma_px^2. Line distance: 1 axis."""
    rng = np.random.default_rng(1) if rng is None else rng
    G, v = 5.991, 2 * sigma_px ** 2 / sigma ** 2
    cH = v * (rng.standard_normal((n, 2)) ** 2).sum(1)
    cF = v * rng.standard_normal(n) ** 2
    sH = np.where(cH < G, G - cH, 0).mean()
    sF = np.where(cF < 3.841, G - cF, 0).mean()
    return sH / (sH + sF)


def derotated_parallax(R, x1, x2, K):
    """Pixel distance between each u1 and where u2 lands after the rotation alone is removed (x2 rotated into camera
    1): the part of the image motion a translation has to explain."""
    p = _h(x2) @ R.T
    return np.linalg.norm((x1 - p[:, :2] / p[:, 2:]) * K[0, 0], axis=1)


def tdir_sigma(E, x1, x2, K, h=1e-7):
    """Gauss-Newton spread (deg) of the translation direction, from the Sampson residuals (pixels) of the matches
    given: R = R0 Exp(dtheta), t = normalise(t0 + B dphi) with B two unit vectors across t0, numerical Jacobian,
    covariance s^2 (J^T J)^-1 with s^2 the residual variance. Returns the larger axis of the t block."""
    from ..core.lie_single import exp_so3
    T, _, _ = relative_pose(E, x1, x2)
    R0, t0 = T[:3, :3], T[:3, 3]
    B = np.linalg.svd(t0[None])[2][1:].T
    Ki = np.linalg.inv(K)
    u1, u2 = x1 @ K[:2, :2].T + K[:2, 2], x2 @ K[:2, :2].T + K[:2, 2]

    def res(p):
        t = t0 + B @ p[3:]
        return sampson(Ki.T @ hat(t / np.linalg.norm(t)) @ R0 @ exp_so3(p[:3]) @ Ki, u1, u2)

    r0 = res(np.zeros(5))
    J = np.stack([(res(h * e) - res(-h * e)) / (2 * h) for e in np.eye(5)], 1)
    C = r0.var() * np.linalg.inv(J.T @ J)
    return np.degrees(np.sqrt(np.linalg.eigvalsh(C[3:, 3:])[-1]))


# ---------------------------------------------------------------- PnP refined by Gauss-Newton on SE(3)

class PnPProblem:
    """Reprojection error of world points X (N, 3) seen at pixels u (N, 2) by a pinhole K, for slamfoundry.opt.solve.
    The state is T_CW (4 x 4), retracted on the right: T Exp(d), d = (rho, theta) (chapter 03). eq-pnp-jac:
    dX_c/dd = [R, -R X^], and d pixel / d X_c is camera.project_jacobian."""

    def __init__(self, X, u, K, sigma=1.0):
        self.X, self.u, self.K, self.s = X, u, K, sigma

    def residual(self, T):
        from ..sensors.camera import project
        return (project(self.X @ T[:3, :3].T + T[:3, 3], self.K) - self.u) / self.s

    def jacobian(self, T):
        from ..sensors.camera import project_jacobian
        R = T[:3, :3]
        Jp = project_jacobian(self.X @ R.T + T[:3, 3], self.K)                  # (N, 2, 3)
        dX = np.concatenate([np.broadcast_to(R, (len(self.X), 3, 3)),
                             -R @ np.stack([hat(x) for x in self.X])], 2)      # (N, 3, 6)
        return (Jp @ dX).reshape(-1, 6) / self.s

    def retract(self, T, d):
        from ..core.lie_single import exp_se3
        return T @ exp_se3(d)


def pnp_gauss_newton(T0, X, u, K, iters=20):
    """Refine T_CW from T0 by Gauss-Newton on the reprojection error (Gao eq. 6.36). Returns T and the history."""
    from ..optim.opt import solve
    return solve(PnPProblem(X, u, K), T0, method="gn", max_iter=iters, dx_tol=1e-12)
