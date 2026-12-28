"""Wheels, legs and GNSS (chapter 23): wheel and leg odometry, GNSS position factors in a GTSAM pose graph, the
closed-form error of a pose graph anchored by periodic fixes, and the rank test for gauge freedom.

Conventions: poses are 4x4 T_WB (slamfoundry.pose). Odometry noise is composed on the right, T_meas = T_rel Exp(xi), with
xi = (rotation, translation) in GTSAM's Pose3 order, so a BetweenFactorPose3 with the same sigmas is the exact model.
Time is counted in frames; q is a variance per frame, R a continuous measurement density (m^2 frame).
"""
from functools import partial

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solveh_banded

from ..optim.opt import SolveReport, extent
from ..core._lazy import module as _lazy_module
gtsam = _lazy_module("gtsam")         # optional dependency: imported at first use

ROT_KNOWN = 1e-5      # rad: sigma of roll, pitch (and yaw, when no heading noise is injected); "known", not zero


# ---------- wheels ----------

def diff_drive(s_right, s_left, b, theta0=0.0):
    """Planar poses (x, y, theta) from the travel of each wheel per step (m), track width b (m).
    eq-diff-drive: s = (s_R + s_L) / 2, dtheta = (s_R - s_L) / b; each step is an arc, so the position moves by the
    chord s sin(dtheta/2) / (dtheta/2) at the mean heading of the step."""
    s_right, s_left = np.asarray(s_right, float), np.asarray(s_left, float)
    s, dth = (s_right + s_left) / 2, (s_right - s_left) / b
    th = theta0 + np.concatenate([[0.0], np.cumsum(dth)])
    chord = s * np.sinc(dth / (2 * np.pi))                  # np.sinc(x) = sin(pi x) / (pi x)
    mid = th[:-1] + dth / 2
    x = np.concatenate([[0.0], np.cumsum(chord * np.cos(mid))])
    y = np.concatenate([[0.0], np.cumsum(chord * np.sin(mid))])
    return np.stack([x, y, th], 1)


# ---------- legs ----------

def leg_body_velocity(omega, p_foot, J, qdot):
    """eq-leg-velocity (SLAM Handbook eq. 12.21): base velocity in the base frame from one stance foot that does not
    slip. omega: base angular rate (gyro), p_foot: foot position in the base frame from forward kinematics,
    J: d p_foot / d q of that leg, qdot: its joint rates."""
    return -np.cross(omega, p_foot) - J @ qdot


# ---------- simulated measurements ----------

def odo_sigmas(sig_t, sig_yaw):
    """Pose3 sigmas (rx, ry, rz, tx, ty, tz) for KITTI's camera frame, where y is the vertical axis."""
    return np.array([ROT_KNOWN, max(sig_yaw, ROT_KNOWN), ROT_KNOWN, sig_t, sig_t, sig_t])


def noisy_odometry(T, sig_t, sig_yaw, rng):
    """Relative motions T_k^-1 T_k+1 of the ground truth, each composed with Exp(xi), xi ~ N(0, diag(0, sig_yaw^2, 0,
    sig_t^2 I3)): translation noise in every axis, heading noise about the vertical (camera y) axis only."""
    n = len(T) - 1
    xi = np.zeros((n, 6))
    xi[:, 1] = rng.normal(0.0, sig_yaw, n) if sig_yaw > 0 else 0.0
    xi[:, 3:] = rng.normal(0.0, sig_t, (n, 3))
    P = [gtsam.Pose3(M) for M in T]
    return [P[k].between(P[k + 1]).compose(gtsam.Pose3.Expmap(xi[k])) for k in range(n)]


def gnss_fixes(T, every, sigma, rng, gap=None):
    """Fixes z = p + v, v ~ N(0, sigma^2 I3), at every `every`-th frame; none inside gap = (first, last + 1).
    Noise is drawn for every fix frame, gap or not, so a run with and without a gap sees the same numbers."""
    frames = np.arange(0, len(T), every)
    z = T[frames, :3, 3] + rng.normal(0.0, sigma, (len(frames), 3))
    keep = np.ones(len(frames), bool) if gap is None else (frames < gap[0]) | (frames >= gap[1])
    return dict(zip(frames[keep].tolist(), z[keep]))


def dead_reckon(odo, T0):
    """Chain the measured relative motions from T0. Returns (N, 4, 4)."""
    out = [gtsam.Pose3(T0)]
    for m in odo:
        out.append(out[-1].compose(m))
    return np.array([p.matrix() for p in out])


# ---------- the graph ----------

def gnss_factor(key, z, sigma):
    """eq-gnss-factor: a unary factor on the translation of one Pose3, residual t - z, isotropic sigma (m).
    It says nothing about orientation: its Jacobian with respect to the rotation part is zero."""
    return gtsam.GPSFactor(key, gtsam.Point3(*z), gtsam.noiseModel.Isotropic.Sigma(3, sigma))


def build_graph(odo, fixes, sigmas, sigma_g, T0=None, upto=None, extra=()):
    """Odometry chain plus GNSS fixes for poses 0..upto-1. T0: optional prior on pose 0 (sigma 1e-6), used only for
    the odometry-only graph; with fixes the graph needs no prior. extra: further factors (the tight-coupling ones).
    Initial values are dead reckoning from T0, or from the first fix with identity rotation. Returns (graph, values)."""
    n = len(odo) + 1 if upto is None else upto
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    nm = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigmas, float))
    start = gtsam.Pose3(T0) if T0 is not None else gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(*fixes[min(fixes)]))
    if T0 is not None:
        g.add(gtsam.PriorFactorPose3(0, start, gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    cur = start
    v.insert(0, cur)
    for k in range(n - 1):
        g.add(gtsam.BetweenFactorPose3(k, k + 1, odo[k], nm))
        cur = cur.compose(odo[k])
        v.insert(k + 1, cur)
    for k, z in fixes.items():
        if k < n:
            g.add(gnss_factor(k, z, sigma_g))
    for f in extra:
        g.add(f)
    return g, v


def solve(graph, values, max_iter=100, report=False):
    """Levenberg-Marquardt with GTSAM's defaults; returns the poses as (N, 4, 4) in key order, and with report=True also a
    SolveReport. Its stop is read from GTSAM after the run: "max_iter", "damping" (lambda at its bound), "cost" (GTSAM's test on
    the fall of the error) or "not finite"; converged is None, because GTSAM's test is not opt.at_minimum."""
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(max_iter)
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
    r = optimizer.optimize()
    poses = np.array([r.atPose3(k).matrix() for k in range(values.size())])
    if not report:
        return poses
    cost = [float(graph.error(values)), float(graph.error(r))]
    finite = bool(np.isfinite(cost).all() and np.isfinite(poses).all())
    stop = ("not finite" if not finite else "max_iter" if optimizer.iterations() >= max_iter else
            "damping" if optimizer.lambda_() >= params.getlambdaUpperBound() else "cost")
    rep = SolveReport(stop=stop, converged=None, cost=cost, accepted=optimizer.iterations(), finite=finite)
    rep.factor_at(layout=partial(_layout, poses))
    return poses, rep.normal_at(partial(_normal_matrix, graph, r))


def _layout(poses):
    """SolveReport.weakest's variables, ("pose", key), in GTSAM's tangent order (theta, rho): 1 rad and the size of the graph."""
    one = np.r_[np.ones(3), np.full(3, extent(poses[:, :3, 3]))]
    return [("pose", k) for k in range(len(poses))], np.repeat(np.arange(len(poses)), 6), np.tile(one, len(poses))


def _normal_matrix(graph, values):
    """J^T J of the whitened graph at values, sparse."""
    A = graph.linearize(values)
    i, j, v = A.sparseJacobian_()                          # one-based triplets; the last column is the right-hand side
    n = values.dim()                                        # from the values: a right-hand side of zeros has no triplets
    J = sp.csc_matrix((v, (i.astype(int) - 1, j.astype(int) - 1)), shape=(int(i.max(initial=1)), n + 1))[:, :n]
    return J.T @ J


def nullity(graph, values):
    """Dimension of the null space of the whitened Jacobian at `values`: the directions no factor can see.
    Rank by numpy.linalg.matrix_rank's default tolerance (largest singular value x max(M, N) x eps)."""
    A, _ = graph.linearize(values).jacobian()
    return A.shape[1] - np.linalg.matrix_rank(A), np.linalg.svd(A, compute_uv=False)


def tight_factor(key, p_true, los, sigma_rho, rng, eps=1e-6):
    """A linearised tight-coupling factor for pseudoranges to distant satellites with unit line-of-sight vectors los
    (m x 3) and an unknown receiver clock. Differencing against the first satellite removes the clock and leaves
    d = H p + n, H = -(u_s - u_0), Cov(n) = sigma^2 (I + 1 1^T). The factor is a GPSFactor on the weighted fix
    z = p_true + Lam^+ H^T Cov(n)^-1 n with information Lam = H^T Cov(n)^-1 H (rank m - 1, at most 3) plus eps I so that
    it can be factorised: eq-tight. With up to four satellites the weights cancel and z = p_true + H^+ n."""
    u = np.asarray(los, float)
    H = -(u[1:] - u[0])
    C = sigma_rho ** 2 * (np.eye(len(H)) + np.ones((len(H), len(H))))
    n = rng.multivariate_normal(np.zeros(len(H)), C)
    Lam = H.T @ np.linalg.solve(C, H)
    z = p_true + np.linalg.pinv(Lam, rcond=1e-9, hermitian=True) @ H.T @ np.linalg.solve(C, n)
    return gtsam.GPSFactor(key, gtsam.Point3(*z), gtsam.noiseModel.Gaussian.Information(Lam + eps * np.eye(3))), Lam


# ---------- closed forms (chapter 23 derivations) ----------

def rw_fix(q, r, N):
    """One axis, position random walk of variance q per frame, a fix of variance r every N frames (eq-rw-fix).
    Returns the steady-state filter variances before (Pm) and after (Pp) a fix, the smoother variance at a fix node,
    and the smoother variance averaged over the N frames of an interval (two-filter formula, eq-rw-smooth)."""
    Pm = (N * q + np.sqrt((N * q) ** 2 + 4 * N * q * r)) / 2
    Pp = Pm * r / (Pm + r)
    at_fix = 1 / (2 / Pm + 1 / r)
    j = np.arange(N)
    mean = np.mean(np.where(j == 0, at_fix, 1 / (1 / (Pp + j * q) + 1 / (Pp + (N - j) * q))))
    return dict(Pm=Pm, Pp=Pp, at_fix=at_fix, mean=mean)


def smoother_gap(Pp, q, G, j):
    """Smoother variance j frames into a gap of G frames between two fixes whose forward and backward filter
    variances are Pp (eq-gap-smooth)."""
    return 1 / (1 / (Pp + j * q) + 1 / (Pp + (G - j) * q))


def coloured_smoother(q, r, N, tau, r_model=None):
    """One axis, the smoother of rw_fix in the continuous limit, given fixes whose errors have variance r and the
    correlation exp(-|dk| / tau) over dk frames, while it assumes white fixes of variance r_model (default r). Returns
    (true error variance, variance the smoother reports): eq-coloured-smooth."""
    rm = r if r_model is None else r_model
    a, lam = np.sqrt(q / (rm * N)), 1 / tau
    return r * a * (2 * a + lam) / (2 * (a + lam) ** 2) + q / (4 * a), np.sqrt(q * rm * N) / 2


def rw_smooth(z, q, r, N, K):
    """Batch smoother of a position random walk over K frames (increment variance q) from fixes z (n_fix, ...) of assumed
    variance r at frames 0, N, 2N, ...: the tridiagonal normal equations, solved as one banded system."""
    diag = np.full(K, 2 / q)
    diag[[0, -1]] = 1 / q
    diag[::N] += 1 / r
    rhs = np.zeros((K,) + z.shape[1:])
    rhs[::N] = z / r
    return solveh_banded(np.vstack([np.full(K, -1 / q), diag]), rhs)


def lateral_steady(qc, Qa, R):
    """Steady state of the lateral channel (y, u = v psi) with y' = u + w_y, u' = w_u, intensities qc and Qa, fixes of
    continuous density R (eq-are). Returns the filter covariance entries p11, p12, p22 and the smoother variance of y,
    p11/2 - p12^2/(2 p22) (eq-lat-smooth); with Qa = 0 the channel is the 1-state one, sqrt(qc R)/2."""
    p12 = np.sqrt(Qa * R)
    p11 = np.sqrt(R * (2 * p12 + qc))
    p22 = p11 * p12 / R
    s = p11 / 2 - (p12 ** 2 / (2 * p22) if p22 > 0 else 0.0)
    return dict(p11=p11, p12=p12, p22=p22, smooth=s)


def vertical_cross(v):
    """J v = e_y x v: the horizontal displacement a small heading error about the vertical (camera y) produces."""
    return np.cross(np.array([0.0, 1.0, 0.0]), v)


def outage_variance(p, f0, qc, sig_r, a1, lat, vbar):
    """Expected squared 3D position error (m^2) of the real-time estimate at frames f0, f0+1, ... of an outage that
    starts after the fix at f0, along the true positions p (N x 3). eq-outage: along-track and vertical start at a1
    and grow by qc per frame; the lateral part starts at p11, the heading error (variance p22 / vbar^2, covariance
    p12 / vbar with the lateral error) and the heading noise injected at every later step move the position by
    psi J (p_j - p_{i+1}), the chord after the step, rotated by 90 degrees. lat: lateral_steady's dict."""
    q = p[f0:] - p[f0]
    n0 = vertical_cross(q[1] / np.linalg.norm(q[1]))
    n0 /= np.linalg.norm(n0)
    out = np.empty(len(q))
    for j in range(len(q)):
        c = vertical_cross(q[j])
        rw = np.sum(np.linalg.norm(vertical_cross(q[j] - q[1:j + 1]), axis=1) ** 2) if j > 1 else 0.0
        out[j] = (2 * a1 + lat["p11"] + lat["p22"] / vbar ** 2 * c @ c + 2 * lat["p12"] / vbar * (n0 @ c)
                  + sig_r ** 2 * rw + 3 * qc * j)
    return out


def drift_variance(p, qc, sig_r):
    """Expected squared 3D position error of dead reckoning from an exact start (eq-drift-chord): 3 qc k from
    translation noise, plus sig_r^2 times the squared horizontal chords from every later step to frame k."""
    out = np.zeros(len(p))
    for k in range(2, len(p)):
        out[k] = sig_r ** 2 * np.sum(np.linalg.norm(vertical_cross(p[k] - p[1:k]), axis=1) ** 2)
    return out + 3 * qc * np.arange(len(p))
