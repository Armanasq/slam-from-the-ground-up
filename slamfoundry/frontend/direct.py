"""Direct image alignment (chapter 11): Lucas-Kanade on 2D affine warps in Baker and Matthews' forwards-additive and
inverse-compositional forms, image pyramids, sparse direct alignment of two frames on SE(3) with an affine brightness
model, and a frame-to-frame direct odometry.

Conventions (chapter 01, chapter 03): pixels (u, v) = (column, row); camera x right, y down, z forward. T21 maps a
point of camera 1 into camera 2 (X2 = R X1 + t), and an SE(3) increment acts on the right, T21 Exp(xi), xi = (rho,
theta) as slamfoundry.lie. Grey levels are floats on the 0 to 255 scale. Nothing here reads ground truth.
"""
import time
import numpy as np
from ..core._lazy import module as _lazy_module
cv2 = _lazy_module("cv2")             # optional dependency: imported at first use
from ..sensors.camera import project, project_jacobian, sgbm_disparity
from .features import bilinear, scharr
from ..core.lie_single import exp_se3
from ..core.pose import inv_T
from .. import _native
from ..core.types import one_of

# DSO's residual pattern: eight pixels spread over a 5 x 5 window, the bottom-right neighbour left out (DSO Fig. 4)
PATTERN = np.array([(0, -2), (-1, -1), (1, -1), (-2, 0), (0, 0), (2, 0), (-1, 1), (0, 2)], float)


def pyramid(img, levels):
    """Level 0 is img as float; level L is cv2.pyrDown applied L times, so a level-L pixel x is x * 2^L at level 0."""
    P = [np.asarray(img, float)]
    for _ in range(levels):
        P.append(cv2.pyrDown(P[-1]))
    return P


def inside(u, shape, m=1.0):
    return (u[:, 0] >= m) & (u[:, 0] <= shape[1] - 1 - m) & (u[:, 1] >= m) & (u[:, 1] <= shape[0] - 1 - m)


# ---------------------------------------------------------------- 2D: Lucas-Kanade on affine warps

def affine_matrix(p):
    """eq-lk-affine: W(x; p) = [[1 + p1, p3, p5], [p2, 1 + p4, p6]] x, as a 3 x 3 matrix (Baker and Matthews eq. 2)."""
    return np.array([[1 + p[0], p[2], p[4]], [p[1], 1 + p[3], p[5]], [0.0, 0.0, 1.0]])


def affine_params(A):
    return np.array([A[0, 0] - 1, A[1, 0], A[0, 1], A[1, 1] - 1, A[0, 2], A[1, 2]])


def warp(p, x):
    A = affine_matrix(p)
    return x @ A[:2, :2].T + A[:2, 2]


def affine_jacobian(x):
    """dW/dp at (x; p), (N, 2, 6): [[x, 0, y, 0, 1, 0], [0, x, 0, y, 0, 1]], the same for every p (Baker eq. 8)."""
    J = np.zeros((len(x), 2, 6))
    J[:, 0, 0] = J[:, 1, 1] = x[:, 0]
    J[:, 0, 2] = J[:, 1, 3] = x[:, 1]
    J[:, 0, 4] = J[:, 1, 5] = 1.0
    return J


def ic_update(p, dp):
    """eq-lk-ic-update: the warp W(x; p) o W(x; dp)^-1, composed as matrices: first undo dp, then apply p."""
    return affine_params(affine_matrix(p) @ np.linalg.inv(affine_matrix(dp)))


def ic_step(J, r, H):
    """eq-lk-ic: dp = H^-1 sum_x J(x)^T [I(W(x; p)) - T(x)], with J the steepest-descent images of the template
    (its gradient times dW/dp at p = 0) and H = J^T J, which does not depend on p (Baker and Matthews eq. 37)."""
    return np.linalg.solve(H, J.T @ r)


def fa_update(p, dp):
    """eq-lk-fa: the additive update p + dp of the original Lucas-Kanade algorithm."""
    return p + dp


def _scale_p(p, s):
    """Warp parameters in template-centred coordinates at a pyramid level shrunk by s: the translation scales."""
    q = np.array(p, float)
    q[4:] *= s
    return q


def template_grid(center, size, L):
    """Integer pixels of a size x size template centred at center (level-0 pixels), at pyramid level L; returned as
    level-L pixels x and coordinates relative to the centre, xc."""
    c, h = np.asarray(center, float) / 2 ** L, size / 2 ** (L + 1)
    xs, ys = np.arange(np.ceil(c[0] - h), np.floor(c[0] + h) + 1), np.arange(np.ceil(c[1] - h), np.floor(c[1] + h) + 1)
    x = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    return x, x - c


class LevelIterations(list):
    """What align_affine returns beside p: a list of the iterations per level, coarse first, which also says how the finest level ended: stop, "step"
    (below eps), "max_iter" or "lost" (the template left the image), and converged, True only for "step"."""
    stop, converged = "max_iter", False


def align_affine(T, I, center, size, p0, method="ic", levels=0, iters=50, eps=1e-4, history=None):
    """Lucas-Kanade (Baker and Matthews 2004) for an affine warp of a size x size template of image T centred at
    center into image I. The warp acts on template coordinates relative to the centre: a pixel x of the template is
    seen at center + W(x - center; p) in I. method 'fa' is the forwards-additive algorithm (eq-lk-fa, gradient of I at
    the warped pixels, recomputed every iteration), 'ic' the inverse-compositional one (eq-lk-ic, gradient of T,
    Hessian computed once per level). levels > 0 runs coarse to fine on a pyramid. A level stops when the template's
    corners move less than eps pixels in a step. history (a list) receives (level, p at level 0) after each step.
    Returns p (level-0 units) and LevelIterations: the number of iterations per level, with stop and converged of the finest one, in the words of
    opt.SolveReport ("lost" is one it has not). converged says that the solve settled, not that it settled at the right place: a wrong minimum
    settles too."""
    one_of("method", method, ("ic", "fa"))
    PT, PI = pyramid(T, levels), pyramid(I, levels)
    p, n_it = np.array(p0, float), LevelIterations()
    for L in range(levels, -1, -1):
        s = 2.0 ** -L
        x, xc = template_grid(center, size, L)
        cL = np.asarray(center, float) * s
        tpl = PT[L][x[:, 1].astype(int), x[:, 0].astype(int)]
        dW = affine_jacobian(xc)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size * s / 2
        if method == "ic":
            gx, gy = scharr(PT[L])
            gx, gy = gx[x[:, 1].astype(int), x[:, 0].astype(int)], gy[x[:, 1].astype(int), x[:, 0].astype(int)]
            Jt = gx[:, None] * dW[:, 0] + gy[:, None] * dW[:, 1]              # steepest-descent images of T
            Ht = Jt.T @ Jt                                                    # constant while all pixels are in
        else:
            gIx, gIy = scharr(PI[L])
        pL, k, stop = _scale_p(p, s), 0, "max_iter"
        for k in range(1, iters + 1):
            xw = warp(pL, xc) + cL
            ok = inside(xw, PI[L].shape)
            if ok.sum() < len(x) // 10:                     # the template has left the image: diverged, stop
                n_it.append(k)
                n_it.stop = "lost"
                return _scale_p(pL, 1 / s), n_it
            r = bilinear(PI[L], xw[ok, 0], xw[ok, 1]) - tpl[ok]              # I(W(x; p)) - T(x)
            if method == "fa":
                J = bilinear(gIx, xw[ok, 0], xw[ok, 1])[:, None] * dW[ok, 0] + \
                    bilinear(gIy, xw[ok, 0], xw[ok, 1])[:, None] * dW[ok, 1]
                dp = -np.linalg.solve(J.T @ J, J.T @ r)                       # eq-lk-fa
                pL = fa_update(pL, dp)
            else:
                J = Jt[ok]
                dp = ic_step(J, r, Ht if ok.all() else J.T @ J)
                pL = ic_update(pL, dp)
            if history is not None:
                history.append((L, _scale_p(pL, 1 / s)))
            if np.abs(warp(dp, corners) - corners).max() < eps:
                stop = "step"
                break
        p = _scale_p(pL, 1 / s)
        n_it.append(k)
    n_it.stop, n_it.converged = stop, stop == "step"
    return p, n_it


def corner_rms(p, q, size):
    """Baker and Matthews' error: RMS distance between where two warps send the template's corners (pixels)."""
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2
    return float(np.sqrt(((warp(p, c) - warp(q, c)) ** 2).sum(1).mean()))


def ssd_surface(T, I, center, size, offsets, L):
    """Mean squared photometric error of the template against I, for translations offsets (level-0 pixels), with
    both images at pyramid level L. The cost surface a pure-translation Lucas-Kanade descends."""
    PT, PI = pyramid(T, L), pyramid(I, L)
    x, xc = template_grid(center, size, L)
    tpl = PT[L][x[:, 1].astype(int), x[:, 0].astype(int)]
    out = np.full(len(offsets), np.nan)
    for i, o in enumerate(np.asarray(offsets, float)):
        xw = x + o / 2 ** L
        ok = inside(xw, PI[L].shape)
        out[i] = np.mean((bilinear(PI[L], xw[ok, 0], xw[ok, 1]) - tpl[ok]) ** 2)
    return out


# ---------------------------------------------------------------- SE(3): sparse direct alignment of two frames

def _cells(A, n):
    """The whole n x n cells of an image, each as one row: (rows of cells, columns of cells, n n)."""
    h, w = A.shape[0] // n, A.shape[1] // n
    return A[:h * n, :w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, n * n)


def _select(img, ok, cell, block, g_th):
    """The choice of select_points among the pixels where ok is True: integer pixels (N, 2)."""
    gx, gy = scharr(img)
    g = np.hypot(gx, gy)
    H, W = g.shape
    thr = np.zeros_like(g)
    h, w = H // block * block, W // block * block
    thr[:h, :w] = np.repeat(np.repeat(np.median(_cells(g, block), axis=2) + g_th, block, 0), block, 1)
    for y0 in range(0, H, block):                                                # what is left of the blocks at the right and lower edge
        for x0 in range(0 if y0 == h else w, W, block):
            thr[y0:y0 + block, x0:x0 + block] = np.median(g[y0:y0 + block, x0:x0 + block]) + g_th
    c = _cells(np.where(ok & (g > thr), g, -1.0), cell)
    j = np.argmax(c, 2)
    y, x = np.nonzero(np.take_along_axis(c, j[..., None], 2)[..., 0] > 0)
    j = j[y, x]
    return np.c_[cell * x + j % cell, cell * y + j // cell]


def select_points(img, depth, cell=16, block=32, g_th=7.0, z_range=(0.5, 80.0), border=8):
    """DSO's candidate selection without its adaptive cell size: in each cell x cell square, the pixel with the
    largest gradient magnitude, kept when it exceeds the median magnitude of its block x block region plus g_th
    (grey levels per pixel) and has a valid depth in z_range. Returns pixels (N, 2) and depths (N,)."""
    ok = np.isfinite(depth) & (depth > z_range[0]) & (depth < z_range[1])
    ok[:border], ok[-border:], ok[:, :border], ok[:, -border:] = False, False, False, False
    u = _select(np.asarray(img, float), ok, cell, block, g_th)
    return u.astype(float), depth[u[:, 1], u[:, 0]].astype(float)


def backproject(u, z, K):
    return np.c_[(u - K[:2, 2]) / np.diag(K)[:2] * z[:, None], z]


def pose_rows(g, X):
    """Rows g^T [I, -hat(X)] for (N, 3) row vectors g: the derivative of a scalar through the point Exp(xi) X,
    xi = (rho, theta) at 0, since -g^T hat(X) = (X x g)^T."""
    return np.c_[g, np.cross(X, g)]


def brightness_terms(ref, a, b):
    """eq-direct-affine: the reference intensities as the current frame should see them, e^a I1 + b, and the
    derivatives of the residual r = I2(u') - e^a I1 - b with respect to a and b."""
    return np.exp(a) * ref + b, -np.exp(a) * ref, -np.ones_like(ref)


def _reference(I1, uL, X, KL):
    """Grey values of the points in the reference image and their Jacobian for method 'ic': ref (N,), J (N, 6)."""
    g1x, g1y = scharr(I1)
    gr = np.stack([bilinear(g1x, uL[:, 0], uL[:, 1]), bilinear(g1y, uL[:, 0], uL[:, 1])], 1)
    J_ic = pose_rows(np.einsum("ni,nij->nj", gr, project_jacobian(X, KL)), X)   # eq-direct-jac-ic
    return bilinear(I1, uL[:, 0], uL[:, 1]), J_ic


def _step(I2, ref, J_ic, X, KL, T, a, b, k, brightness=True, last=np.inf, grad2=None):
    """The sums of one Gauss-Newton step over the n points inside the image: n, the Huber cost, the squared residuals, H and g in
    the order (rho, theta, a, b). H and g are None when n < 50 or the mean cost is above last. grad2, the gradient of I2, gives the
    Jacobian of method 'fc' in place of J_ic. The compiled twin knows neither this nor brightness, and always returns H and g."""
    q = X @ T[:3, :3].T + T[:3, 3]
    ok = q[:, 2] > 0.1
    u2 = np.full((len(X), 2), -1.0)
    u2[ok] = project(q[ok], KL)
    ok &= inside(u2, I2.shape)
    n = int(ok.sum())
    if n < 50:
        return n, 0.0, 0.0, None, None
    pred, da, db = brightness_terms(ref[ok], a, b)
    r = bilinear(I2, u2[ok, 0], u2[ok, 1]) - pred                            # eq-direct-cost
    w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))                        # Huber weights
    cost, square = np.sum(np.where(np.abs(r) <= k, 0.5 * r * r, k * (np.abs(r) - 0.5 * k))), np.sum(r ** 2)
    if cost / n > last:
        return n, cost, square, None, None
    if grad2 is None:
        J = np.exp(a) * J_ic[ok]
    else:
        g2 = np.stack([bilinear(g, u2[ok, 0], u2[ok, 1]) for g in grad2], 1)
        J = pose_rows(np.einsum("ni,nij->nj", g2, project_jacobian(q[ok], KL)) @ T[:3, :3], X[ok])
    if brightness:
        J = np.c_[J, da, db]
    Jw = J * w[:, None]
    return n, cost, square, Jw.T @ J, Jw.T @ r


def align_se3(I1, I2, u, z, K, T21=None, ab=(0.0, 0.0), levels=4, method="ic", brightness=True, iters=30,
              k=10.0, tol=1e-6, pattern=PATTERN, pyr1=None, pyr2=None):
    """Sparse direct alignment (eq-direct-cost): the pose T21 and the brightness (a, b) that make the current image
    I2 at the projections of the points (pixels u of I1 with depths z, each spread over pattern) match e^a I1 + b.
    Gauss-Newton with a Huber kernel at k grey levels (IRLS), coarse to fine over levels + 1 pyramid levels; within
    a level, a step that raises the robust cost is undone and the level ends (Gao's code keeps that step instead; chapter 11, exercise 6), and it also ends when the
    step is below tol. method 'fc' takes the Jacobian from the current image at the warped points (eq-direct-jac-fc),
    'ic' from the reference image at the reference points, computed once per level (eq-direct-jac-ic). brightness
    False fixes (a, b). Returns T21, (a, b) and a dict: iterations per level, the RMS and the share of residuals
    inside the image at the end, the seconds per iteration, and lost: at the finest level fewer than 50 points were left
    in the image. stop says how the finest level ended, in the words of opt.SolveReport: "step" (below tol), "cost" (it
    fell no more), "max_iter", or "lost", which SolveReport has not. converged: True after "step", False after "max_iter"
    and "lost", and None after "cost", which is not judged: a step that raised the cost may be the noise of the images at
    the answer (steps of 0.1 mm on KITTI) or an overshoot far from it. Settled is not right: a wrong minimum settles too,
    and shows only, if at all, in a large RMS."""
    one_of("method", method, ("ic", "fc"))
    T = np.eye(4) if T21 is None else np.array(T21, float)
    a, b = map(float, ab)
    P1 = pyr1 if pyr1 is not None else pyramid(I1, levels)
    P2 = pyr2 if pyr2 is not None else pyramid(I2, levels)
    uu = (u[:, None, :] + pattern[None]).reshape(-1, 2)
    X = backproject(uu, np.repeat(z, len(pattern)), K)                       # reference points, camera 1
    info = {"iters": [], "sec_per_iter": 0.0}
    n_tot, t_tot, rms, share = 0, 0.0, np.nan, 0.0
    kernel, m = _native.load("direct") if method == "ic" else None, 8 if brightness else 6
    for L in range(levels, -1, -1):
        s = 2.0 ** -L
        KL = np.diag([s, s, 1.0]) @ K
        if method == "ic":
            ref, J_ic = (kernel.reference if kernel else _reference)(P1[L], uu * s, X, KL)
        else:
            ref, grad2 = bilinear(P1[L], uu[:, 0] * s, uu[:, 1] * s), scharr(P2[L])
        last, it, stop = np.inf, 0, "max_iter"
        for it in range(1, iters + 1):
            t0 = time.perf_counter()
            if kernel:
                n, cost, square, H, g = kernel.step(P2[L], ref, J_ic, X, KL, T, a, b, k)
            elif method == "ic":
                n, cost, square, H, g = _step(P2[L], ref, J_ic, X, KL, T, a, b, k, brightness, last)
            else:
                n, cost, square, H, g = _step(P2[L], ref, None, X, KL, T, a, b, k, brightness, last, grad2)
            if n < 50:                                       # too few points left in the image: stop here
                stop = "lost"
                break
            if cost / n > last:                                                      # undo the last step
                T, a, b = T_prev, a_prev, b_prev
                stop = "cost"
                break
            last, rms, share = cost / n, float(np.sqrt(square / n)), n / len(X)
            d = -np.linalg.solve(H[:m, :m] + 1e-9 * np.eye(m), g[:m])
            T_prev, a_prev, b_prev = T, a, b
            T = T @ exp_se3(d[:6])
            if brightness:
                a, b = a + d[6], b + d[7]
            t_tot += time.perf_counter() - t0
            n_tot += 1
            if np.linalg.norm(d[:6]) < tol:
                stop = "step"
                break
        info["iters"].append(it)
    info["rms"], info["valid"], info["lost"] = rms, share, n < 50   # at the last accepted state
    info["stop"], info["converged"] = stop, None if stop == "cost" else stop == "step"
    info["sec_per_iter"] = t_tot / max(n_tot, 1)
    return T, (a, b), info


# ---------------------------------------------------------------- odometry

def stereo_depth(left, right, f, b, row_offset=0.0):
    """Depth map (m, NaN where unknown) from slamfoundry.camera's semi-global matcher. A rectified pair whose rows still
    disagree by row_offset pixels (EuRoC, chapter 10) has its right image shifted back by that much first."""
    if row_offset:
        right = cv2.warpAffine(right, np.float32([[1, 0, 0], [0, 1, row_offset]]), right.shape[::-1],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    d = sgbm_disparity(left, right)
    return f * b / d


def direct_vo(frames, K, b, levels=4, method="ic", brightness=True, row_offset=0.0, cell=16):
    """Frame-to-frame sparse direct odometry over (left, right) uint8 pairs: every frame selects points with stereo
    depth (select_points, stereo_depth), and the next frame is aligned to it with align_se3, started from the
    previous relative motion (constant velocity) and the previous brightness. Returns T_WC (N, 4, 4) and per-frame
    statistics: a, b, RMS, share inside, iterations, points and seconds."""
    f = K[0, 0]
    poses, st = [np.eye(4)], {k: [] for k in ("a", "b", "rms", "valid", "n_pts", "sec")}
    prev, T21, ab = None, np.eye(4), (0.0, 0.0)
    for i, (L, R) in enumerate(frames):
        t0 = time.perf_counter()
        P = pyramid(L, levels)
        if prev is not None:
            T21, ab, info = align_se3(None, None, prev[1], prev[2], K, T21, ab if brightness else (0.0, 0.0), levels,
                                      method, brightness, pyr1=prev[0], pyr2=P)
            poses.append(poses[-1] @ inv_T(T21))
            for k_, v in zip(st, (ab[0], ab[1], info["rms"], info["valid"], len(prev[1]))):
                st[k_].append(v)
        u, z = select_points(L, stereo_depth(L, R, f, b, row_offset), cell)
        prev = (P, u, z)
        if i:
            st["sec"].append(time.perf_counter() - t0)
    return np.array(poses), {k: np.array(v) for k, v in st.items()}
