"""Camera models (chapter 07): pinhole projection with radial-tangential or equidistant distortion, the projection
Jacobian, iterative undistortion, stereo depth, and planar calibration (Zhang's closed form, then least squares).

Conventions: camera frame x right, y down, z forward. K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]] (s = skew, usually 0).
Radial-tangential coefficients in OpenCV and EuRoC order (k1, k2, p1, p2[, k3]). Equidistant (Kannala-Brandt)
coefficients (k1, k2, k3, k4), as in cv2.fisheye and ORB-SLAM3's KannalaBrandt8.
"""
import re
import numpy as np
from scipy.optimize import least_squares
from ..core.pose import R_to_rotvec, inv_T, project_to_SO3, rotvec_to_R


# ---------------------------------------------------------------- projection

def _lens(model):
    """The lens model as it is named here, "radtan" or "equidistant". EuRoC's "radial-tangential" and ROS' "plumb_bob" are other
    names of radtan. Any other name is refused: it would be taken for one of the two."""
    if model in ("radial-tangential", "plumb_bob"):
        return "radtan"
    if model not in ("radtan", "equidistant"):
        raise ValueError(f"lens model {model!r}: there are radtan and equidistant")
    return model


def _radtan(dist):
    k = list(dist)
    if any(k[5:]):
        raise ValueError(f"radtan has the 5 coefficients k1 k2 p1 p2 k3; of {len(k)} given, one past the fifth is not 0")
    return (k + [0.0] * 5)[:5]


def distort(xn, dist, model="radtan"):
    """Undistorted normalised coordinates (N, 2) to distorted normalised coordinates (N, 2)."""
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    model = _lens(model)
    if model == "radtan":                                         # eq-radtan
        k1, k2, p1, p2, k3 = _radtan(dist)
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        return np.column_stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y])   # column_stack: np.c_ is 3x slower
    return _equidistant(np.c_[xn, np.ones(len(xn))], dist)


def _equidistant(X, k):
    """eq-equidistant: theta_d = theta (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8), along the ray's azimuth.
    Uses the 3D ray, so rays at or beyond 90 deg from the axis project too."""
    rho = np.hypot(X[:, 0], X[:, 1])
    th = np.arctan2(rho, X[:, 2])
    th2 = th * th
    thd = th * (1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * k[3]))))
    tiny = rho < 1e-12
    g = np.where(tiny, 1 / X[:, 2], thd / np.where(tiny, 1.0, rho))  # on the axis thd/rho -> 1/z
    return g[:, None] * X[:, :2]


def project(X, K, dist=(), model="radtan"):
    """Points (N, 3) in the camera frame to pixels (N, 2). eq-pinhole after distortion."""
    X = np.asarray(X, float)
    if _lens(model) == "equidistant":
        xd = _equidistant(X, dist)
    else:
        xd = distort(X[:, :2] / X[:, 2:3], dist, "radtan")
    return np.column_stack([K[0, 0] * xd[:, 0] + K[0, 1] * xd[:, 1] + K[0, 2], K[1, 1] * xd[:, 1] + K[1, 2]])


def distort_jacobian(xn, dist):
    """d(distorted)/d(undistorted) for the radial-tangential model, (N, 2, 2)."""
    k1, k2, p1, p2, k3 = _radtan(dist)
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    dr = k1 + 2 * k2 * r2 + 3 * k3 * r2**2                        # d radial / d r2
    J = np.empty((len(xn), 2, 2))
    J[:, 0, 0] = radial + 2 * x * x * dr + 2 * p1 * y + 6 * p2 * x
    J[:, 0, 1] = 2 * x * y * dr + 2 * p1 * x + 2 * p2 * y
    J[:, 1, 0] = 2 * x * y * dr + 2 * p1 * x + 2 * p2 * y
    J[:, 1, 1] = radial + 2 * y * y * dr + 6 * p1 * y + 2 * p2 * x
    return J


def project_jacobian(X, K, dist=(), model="radtan"):
    """d(pixel)/d(point) of project(), (N, 2, 3). eq-proj-jac: the chain pixel <- distorted <- normalised <- point."""
    model = _lens(model)
    X = np.asarray(X, float)
    A = np.array([[K[0, 0], K[0, 1]], [0.0, K[1, 1]]])
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    if model == "radtan":
        dn = np.zeros((len(X), 2, 3))                              # d normalised / d point
        dn[:, 0, 0] = dn[:, 1, 1] = 1 / z
        dn[:, 0, 2], dn[:, 1, 2] = -x / z**2, -y / z**2
        return A @ distort_jacobian(X[:, :2] / X[:, 2:3], dist) @ dn
    k = dist
    rho = np.maximum(np.hypot(x, y), 1e-12)   # ponytail: points exactly on the optical axis are not supported here
    th = np.arctan2(rho, z)
    th2 = th * th
    thd = th * (1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * k[3]))))
    dthd = 1 + th2 * (3 * k[0] + th2 * (5 * k[1] + th2 * (7 * k[2] + th2 * 9 * k[3])))
    s2 = rho**2 + z**2
    g = thd / rho
    dg_drho = (dthd * z / s2 * rho - thd) / rho**2
    dg_dz = -dthd / s2
    dg = np.stack([dg_drho * x / rho, dg_drho * y / rho, dg_dz], 1)  # (N, 3)
    J = np.stack([x, y], 1)[:, :, None] * dg[:, None, :]
    J[:, 0, 0] += g
    J[:, 1, 1] += g
    return A @ J


# ---------------------------------------------------------------- undistortion

def _equidistant_theta(thd, k, iters=20):
    """Solve theta_d(theta) = thd for theta by Newton's method (radial only, so one unknown per point)."""
    th = thd.copy()
    for _ in range(iters):
        t2 = th * th
        f = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - thd
        th = th - f / (1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3]))))
    return th


def undistort(xd, dist, model="radtan", iters=20):
    """Distorted normalised (N, 2) to undistorted normalised (N, 2) by Newton's method. eq-undistort-newton.
    Returns (xn, the largest remaining residual in normalised units). For the equidistant model, rays at 90 deg or
    more from the optical axis have no normalised coordinates (z = 1 is never reached) and come back as NaN; use
    unproject() for those."""
    model, xd = _lens(model), np.asarray(xd, float)
    if model == "equidistant":
        thd = np.hypot(xd[:, 0], xd[:, 1])
        th = _equidistant_theta(thd, dist, iters)
        ok = th < np.pi / 2
        scale = np.where(thd > 1e-12, np.tan(np.where(ok, th, 0.0)) / np.where(thd > 1e-12, thd, 1.0), 1.0)
        xn = np.where(ok[:, None], xd * scale[:, None], np.nan)
        return xn, np.nanmax(np.abs(distort(xn[ok], dist, model) - xd[ok]), initial=0.0)
    xn = xd.copy()
    for _ in range(iters):
        r = distort(xn, dist) - xd
        xn = xn - np.linalg.solve(distort_jacobian(xn, dist), r[:, :, None])[:, :, 0]
    return xn, np.abs(distort(xn, dist) - xd).max()


def _fold(k):
    """The first r > 0 at which r (1 + k1 r^2 + k2 r^4 + ...) stops growing, or inf: no lens shows what lies beyond it."""
    s = np.roots([(2 * i + 1) * k[i - 1] for i in range(len(k), 0, -1)] + [1.0])
    s = s.real[(np.abs(s.imag) < 1e-12) & (s.real > 0)]
    return np.sqrt(s.min()) if len(s) else np.inf


def unproject(uv, K, dist=(), model="radtan"):
    """Pixels (N, 2) to unit bearing vectors (N, 3), the inverse of project() up to depth. Works at any angle
    the lens covers, including fisheye rays beyond 90 deg. With barrel distortion the image radius can have a largest
    value; a pixel farther out is the image of no ray and comes back as NaN. So can one just inside, on a lens far
    stronger than any on the market, when Newton's method does not find its ray."""
    xd = pixel_to_normalised(np.asarray(uv, float), K)
    if _lens(model) == "equidistant":
        thd = np.hypot(xd[:, 0], xd[:, 1])
        th = _equidistant_theta(thd, dist)
        a = xd / np.where(thd > 1e-12, thd, 1.0)[:, None]          # unit azimuth direction in the image
        v = np.c_[np.sin(th)[:, None] * a, np.cos(th)]
        back = th * (1 + sum(k * th ** (2 * i) for i, k in enumerate(dist, 1)))
        ok = (np.abs(back - thd) < 1e-9) & (th >= 0) & (th <= min(np.pi, _fold(dist)))
        return np.where(ok[:, None], v, np.nan)
    xn, _ = undistort(xd, dist)
    J = distort_jacobian(xn, dist)
    ok = np.abs(distort(xn, dist) - xd).max(1) < 1e-9                 # Newton arrived,
    k1, k2, _, _, k3 = _radtan(dist)                                  # and on the branch that holds the optical axis; the 2 %
    ok &= (np.linalg.det(J) > 0) & ((xn * xd).sum(1) >= 0) & (np.hypot(*xn.T) < 1.02 * _fold((k1, k2, k3)))    # are for p1, p2
    v = np.c_[xn, np.ones(len(xn))]
    return np.where(ok[:, None], v / np.linalg.norm(v, axis=1, keepdims=True), np.nan)


def pixel_to_normalised(uv, K):
    """Remove K only (no distortion): pixels (N, 2) to distorted normalised coordinates."""
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    return np.c_[(uv[:, 0] - K[0, 2] - K[0, 1] * y) / K[0, 0], y]


def rectify_map(K, dist, R, K_new, size, model="radtan"):
    """eq-rectify-map: for every pixel of an image with matrix K_new and orientation R (R takes raw camera coordinates to
    the new frame), where to sample the raw image. Float32 maps for cv2.remap. This is the forward model, not
    undistort(): each output pixel is a known ray, turned back into the raw camera and projected through its lens."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    xn = pixel_to_normalised(np.c_[u.ravel(), v.ravel()], K_new)
    uv = project(np.c_[xn, np.ones(len(xn))] @ R, K, dist, model)      # a row times R is R^T times the column
    return uv[:, 0].reshape(h, w).astype(np.float32), uv[:, 1].reshape(h, w).astype(np.float32)


def undistort_map(K, dist, size, model="radtan"):
    """rectify_map with no rotation and the same K: the undistorted image."""
    return rectify_map(K, dist, np.eye(3), K, size, model)


# ---------------------------------------------------------------- stereo

def rectifying_rotations(R10, t10):
    """Rotations that rectify a side-by-side pair, from X1 = R10 X0 + t10. Returns (R0, R1, b): R0 X0 and R1 X1 have
    equal y and z and differ by b along x (eq-rectify-condition); b > 0 when camera 1 is on the right.
    The free angle, a turn of both cameras about the baseline, is set as cv2.stereoRectify sets it: half of R10 to each
    camera, then the smallest turn that puts the baseline on x."""
    half = rotvec_to_R(R_to_rotvec(R10) / 2)
    t = half.T @ t10                                              # both cameras now share the mean orientation
    if abs(t[0]) <= abs(t[1]):
        raise ValueError("the baseline is closer to the y axis than to x: not a side-by-side pair")
    x = np.array([np.sign(t[0]), 0.0, 0.0])
    axis, n = np.cross(t, x), np.linalg.norm(t)
    s = np.linalg.norm(axis)
    turn = rotvec_to_R(axis / s * np.arctan2(s, t @ x)) if s > 0 else np.eye(3)
    return turn @ half, turn @ half.T, -x[0] * n


def stereo_from_P(P_left, P_right):
    """Focal length f (px) and baseline b (m) of a rectified pair from 3x4 projection matrices P = K [I | t],
    as in KITTI's calib.txt: P[0, 3] = -f * (x of the camera centre), so b = (P_left[0,3] - P_right[0,3]) / f."""
    f = P_left[0, 0]
    return f, (P_left[0, 3] - P_right[0, 3]) / f


def depth_from_disparity(d, f, b):
    """eq-depth-disparity: z = f b / d. Disparities <= 0 or NaN give NaN."""
    d = np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, f * b / d, np.nan)


def depth_sigma(z, f, b, sigma_d):
    """eq-depth-sigma: first-order depth standard deviation from a disparity standard deviation."""
    return np.asarray(z, float) ** 2 * sigma_d / (f * b)


def sgbm_disparity(left, right, num_disp=128, block=5):
    """Semi-global block matching (OpenCV) on 8-bit rectified images. Returns disparity in pixels, NaN where invalid.
    The settings are the course's, fixed once, not tuned on the scoring data."""
    import cv2
    m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block, P1=8 * block * block,
                              P2=32 * block * block, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                              speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = m.compute(left, right).astype(np.float32) / 16.0          # SGBM returns fixed point, 4 fractional bits
    d[d <= 0] = np.nan
    return d


# ---------------------------------------------------------------- dataset camera files

def euroc_camera(seq="V2_01_easy", cam="cam0"):
    """K, distortion, resolution and model names from an EuRoC <cam>/sensor.yaml, without a YAML dependency."""
    from ..io.datasets import euroc_dir
    text = (euroc_dir(seq) / cam / "sensor.yaml").read_text()

    def vec(key):
        return np.array(re.search(key + r":\s*\[([^\]]*)\]", text).group(1).split(","), float)
    fu, fv, cu, cv = vec("intrinsics")
    model = re.search(r"distortion_model:\s*(\S+)", text).group(1)
    if model != "radial-tangential":
        raise ValueError(f"{seq}/{cam}: distortion model {model!r}, only 'radial-tangential' is read")
    K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]])
    return K, vec("distortion_coefficients"), tuple(int(x) for x in vec("resolution")), model


def euroc_cameras(seq="V2_01_easy"):
    """{"cam0": the left, "cam1": the right camera} of an EuRoC flight as io.kalibr.Camera, the form that io.kalibr.cameras reads from a file. T_CC0 of
    cam1 is T_BS1^-1 T_BS0 from the two sensor.yaml files. The cameras are triggered with the IMU, so t_d is 0."""
    from ..io.datasets import euroc_dir, yaml_T
    from ..io.kalibr import Camera
    out = {}
    for c in "cam0", "cam1":
        (K, dist, size, _), T_BC = euroc_camera(seq, c), yaml_T(euroc_dir(seq) / c / "sensor.yaml")
        T_BC0 = out["cam0"].T_BC if out else T_BC
        out[c] = Camera(K, dist, "radtan", size, T_BC, inv_T(T_BC) @ T_BC0 if out else np.eye(4), 0.0, None)
    return out


# ---------------------------------------------------------------- calibration from a plane

def homography(P, uv):
    """DLT homography with Hartley normalisation, mapping plane points P (N, 2) to pixels uv (N, 2)."""
    def norm(a):
        m, s = a.mean(0), np.sqrt(2) / np.sqrt(((a - a.mean(0)) ** 2).sum(1)).mean()
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    Ta, Tb = norm(P), norm(uv)
    a = (np.c_[P, np.ones(len(P))]) @ Ta.T
    b = (np.c_[uv, np.ones(len(uv))]) @ Tb.T
    A = np.zeros((2 * len(P), 9))
    A[0::2, 0:3], A[0::2, 6:9] = a, -b[:, :1] * a
    A[1::2, 3:6], A[1::2, 6:9] = a, -b[:, 1:2] * a
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ H @ Ta
    return H / H[2, 2]


def zhang_V(Hs):
    """Zhang's 2n x 6 system V b = 0 (Zhang 1998, eqs. 7 to 9)."""
    def v(H, i, j):
        h, g = H[:, i], H[:, j]
        return [h[0] * g[0], h[0] * g[1] + h[1] * g[0], h[1] * g[1],
                h[2] * g[0] + h[0] * g[2], h[2] * g[1] + h[1] * g[2], h[2] * g[2]]
    return np.array([r for H in Hs for r in (v(H, 0, 1), np.subtract(v(H, 0, 0), v(H, 1, 1)))])


def zhang_closed_form(Hs, skew=True):
    """Intrinsics K from plane homographies (eq-zhang-b, Zhang 1998, Sect. 3.1 and Appendix B).
    skew=False adds Zhang's skewless row [0, 1, 0, 0, 0, 0] b = 0. Returns None if B is not positive definite,
    which is what a degenerate set of views (for example all parallel to the image) produces."""
    V = zhang_V(Hs)
    if not skew:
        V = np.r_[V, [[0, 1, 0, 0, 0, 0]]]
    b = np.linalg.svd(V)[2][-1]
    B11, B12, B22, B13, B23, B33 = b if b[0] > 0 else -b
    den = B11 * B22 - B12**2
    if B11 <= 0 or den <= 0:
        return None
    v0 = (B12 * B13 - B11 * B23) / den
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    if lam <= 0:
        return None
    al = np.sqrt(lam / B11)
    be = np.sqrt(lam * B11 / den)
    ga = -B12 * al**2 * be / lam
    u0 = ga * v0 / be - B13 * al**2 / lam
    return np.array([[al, ga, u0], [0, be, v0], [0, 0, 1.0]])


def zhang_extrinsics(K, H):
    """Board pose (R, t) from K and one homography (Zhang 1998, Sect. 3.1), R projected onto SO(3)."""
    Ki = np.linalg.inv(K)
    lam = 1 / np.linalg.norm(Ki @ H[:, 0])
    r1, r2, t = lam * Ki @ H[:, 0], lam * Ki @ H[:, 1], lam * Ki @ H[:, 2]
    R = project_to_SO3(np.c_[r1, r2, np.cross(r1, r2)])
    if t[2] < 0:                                                  # the board must be in front of the camera
        R, t = R @ np.diag([-1.0, -1.0, 1.0]), -t
    return R, t


class Calibration:
    """Parameter vector for planar calibration: intrinsics (fx, fy, cx, cy[, skew], n_dist radial-tangential
    coefficients) then, per view, a rotation vector and a translation (board to camera)."""

    def __init__(self, n_views, n_dist=4, skew=False):
        self.nv, self.nd, self.skew = n_views, n_dist, skew
        self.ni = 4 + skew + n_dist

    def pack(self, K, dist, rvecs, tvecs):
        k = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]] + ([K[0, 1]] if self.skew else []) + list(dist[:self.nd])
        return np.r_[k, np.ravel(np.c_[rvecs, tvecs])]

    def unpack(self, p):
        fx, fy, cx, cy = p[:4]
        s = p[4] if self.skew else 0.0
        K = np.array([[fx, s, cx], [0, fy, cy], [0, 0, 1.0]])
        poses = p[self.ni:].reshape(self.nv, 6)
        return K, p[4 + self.skew:self.ni], poses[:, :3], poses[:, 3:]

    def residuals(self, p, P, uvs):
        """Reprojection errors (eq-calib-cost) for board points P (M, 3) and observed pixels uvs (n_views, M, 2)."""
        K, dist, rv, tv = self.unpack(p)
        Rs = np.array([rotvec_to_R(r) for r in rv])
        Xc = np.einsum("vij,mj->vmi", Rs, P) + tv[:, None, :]       # every view at once
        return (project(Xc.reshape(-1, 3), K, dist) - uvs.reshape(-1, 2)).ravel()

    def jacobian(self, p, P, uvs, rel=1e-6):
        """Dense Jacobian of residuals() by central differences, accurate to about 1e-10 relative (enough to see a
        rank deficiency). Views are independent, so one parameter of every view is perturbed at once: 2 (ni + 6)
        evaluations instead of 2 n."""
        m2 = 2 * len(P)
        J = np.zeros((m2 * self.nv, len(p)))
        for j in range(self.ni + 6):
            idx = [j] if j < self.ni else self.ni + (j - self.ni) + 6 * np.arange(self.nv)
            h = rel * np.maximum(1.0, np.abs(p[idx]))
            e = np.zeros(len(p)); e[idx] = h
            d = (self.residuals(p + e, P, uvs) - self.residuals(p - e, P, uvs))
            if j < self.ni:
                J[:, j] = d / (2 * h[0])
            else:
                for i, col in enumerate(idx):
                    J[m2 * i:m2 * (i + 1), col] = d[m2 * i:m2 * (i + 1)] / (2 * h[i])
        return J


def covariance(J, s2=1.0):
    """eq-calib-cov: s2 (J^T J)^-1, with the columns of J scaled to unit norm before inverting. Unscaled, J^T J of a
    calibration can have a condition number beyond 1e16, and a pseudo-inverse then silently drops a near-null
    direction and reports almost no variance along it (found on parallel views; see the chapter 07 ledger)."""
    c = np.linalg.norm(J, axis=0)
    Js = J / c
    return s2 * np.linalg.pinv(Js.T @ Js, rcond=1e-15) / np.outer(c, c)


def calibrate(P, uvs, n_dist=4, skew=False, init=None, fixed_f=None, uncertainty=True):
    """Planar calibration. P: board points (M, 3) with z = 0; uvs: (n_views, M, 2) pixels.
    init: (K, dist, rvecs, tvecs) to start from; default is Zhang's closed form with zero distortion.
    fixed_f: hold fx and fy at these values (for a profile of the cost over focal length).
    The solver is scipy's least_squares; chapter 05 builds one. Returns a dict with the estimate, the RMS
    reprojection error, the parameter covariance s^2 (J^T J)^-1 and the singular values of the column-scaled J."""
    uvs = np.asarray(uvs, float)
    cal = Calibration(len(uvs), n_dist, skew)
    if init is None:
        Hs = [homography(P[:, :2], uv) for uv in uvs]
        K0 = zhang_closed_form(Hs, skew)
        if K0 is None:
            raise ValueError("closed form failed: B is not positive definite (degenerate views?)")
        if not skew:
            K0[0, 1] = 0.0
        poses = [zhang_extrinsics(K0, H) for H in Hs]
        init = (K0, np.zeros(n_dist), [R_to_rotvec(R) for R, _ in poses], [t for _, t in poses])
    p0 = cal.pack(*init)
    free = np.ones(len(p0), bool)
    if fixed_f is not None:
        p0[:2], free[:2] = fixed_f, False
    sol = least_squares(lambda q: cal.residuals(_fill(q, p0, free), P, uvs), p0[free], method="lm",
                        jac=lambda q: cal.jacobian(_fill(q, p0, free), P, uvs)[:, free],
                        x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)  # LM, as Zhang used
    p = _fill(sol.x, p0, free)
    r = cal.residuals(p, P, uvs)
    K, dist, rv, tv = cal.unpack(p)
    out = dict(K=K, dist=dist, rvecs=rv, tvecs=tv, p=p, rms=np.sqrt(np.mean(r**2) * 2), nfev=sol.nfev, cal=cal)
    if uncertainty:                                               # eq-calib-cov
        J = cal.jacobian(p, P, uvs)[:, free]
        s2 = r @ r / (len(r) - free.sum())
        cov = np.full((len(p), len(p)), np.nan)
        cov[np.ix_(free, free)] = covariance(J, s2)
        out.update(cov=cov, J=J, sigma2=s2, sv=np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False))
    return out


def _fill(q, p0, free):
    p = p0.copy(); p[free] = q
    return p
