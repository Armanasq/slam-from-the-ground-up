"""Recursive estimation (chapter 04): Kalman and information filters, the unscented transform, a particle filter's
resampling, NEES, and an error-state EKF for attitude from a gyroscope and an accelerometer.

Notation follows Barfoot [@barfoot2026state]: Q is process noise, R is measurement noise (Gao swaps the two letters).
Attitude: R_WB maps body to world; the error is local, R_true = R_est Exp(dtheta), as in Sola [@sola2017quaternion].
"""
import numpy as np
from ..core.pose import hat, rotvec_to_R, R_to_rotvec
from ..core.types import one_of


# ---------- linear-Gaussian ----------

def kf_predict(x, P, F, Q, u=None):
    """eq-kf-predict: x = F x + u, P = F P F^T + Q."""
    x = F @ x + (0 if u is None else u)
    return x, F @ P @ F.T + Q


def kf_update(x, P, z, H, R, form="joseph"):
    """eq-kf-gain, eq-kf-update. form='joseph' (eq-joseph) or 'short' ((I - K H) P).
    Computes in the dtype of P, so float32 inputs show float32 round-off."""
    one_of("form", form, ("joseph", "short"))
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T                     # P H^T S^-1, using the symmetry of P and S
    x = x + K @ (z - H @ x)
    A = np.eye(len(x), dtype=P.dtype) - K @ H
    P = A @ P @ A.T + K @ R @ K.T if form == "joseph" else A @ P
    return x, P


def info_predict(eta, Y, F, Q):
    """Prediction in information form (eta = P^-1 x, Y = P^-1). It needs two inverses: the information form pays
    on prediction what it saves on update."""
    P = F @ np.linalg.inv(Y) @ F.T + Q
    Yn = np.linalg.inv(P)
    return Yn @ (F @ np.linalg.solve(Y, eta)), Yn


def info_update(eta, Y, z, H, R):
    """eq-info-update: Y += H^T R^-1 H, eta += H^T R^-1 z. Each measurement adds; nothing is inverted but R."""
    Ri = np.linalg.inv(R)
    return eta + H.T @ Ri @ z, Y + H.T @ Ri @ H


def linear_chain(K=100, seed=0):
    """A constant-velocity chain in 1D: state (position, velocity), dt = 0.1 s, position measured at every step.
    Returns the model and a simulated run; used by the lab and by exercise.py so both see the same data."""
    rng = np.random.default_rng(seed)
    dt = 0.1
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = 0.5 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])   # white acceleration, density 0.5 m^2/s^3
    H = np.array([[1.0, 0.0]])
    R = np.array([[0.04]])
    x0, P0 = np.array([0.0, 1.0]), np.diag([1.0, 0.25])
    x = rng.multivariate_normal(x0, P0)
    xs, zs = [], []
    for k in range(K):
        if k > 0:
            x = F @ x + rng.multivariate_normal(np.zeros(2), Q)
        xs.append(x)
        zs.append(H @ x + rng.normal(0.0, np.sqrt(R[0, 0]), 1))
    return dict(F=F, Q=Q, H=H, R=R, x0=x0, P0=P0, xs=np.array(xs), zs=np.array(zs))


def batch_chain(ch):
    """The same chain as one weighted least-squares problem: stack the prior, motion and measurement residuals,
    each whitened by the Cholesky factor of its covariance. Returns (A, b) with the MAP estimate argmin |A x - b|."""
    F, Q, H, R, x0, P0, zs = (ch[k] for k in ("F", "Q", "H", "R", "x0", "P0", "zs"))
    K, n, m = len(zs), len(x0), H.shape[0]
    rows, rhs = [], []

    def white(C):
        return np.linalg.inv(np.linalg.cholesky(C))

    def row(blocks):
        r = np.zeros((blocks[0][1].shape[0], K * n))
        for k, B in blocks:
            r[:, k * n:(k + 1) * n] = B
        return r

    W0, Wq, Wr = white(P0), white(Q), white(R)
    rows.append(row([(0, W0)])); rhs.append(W0 @ x0)
    for k in range(K):
        if k > 0:
            rows.append(row([(k - 1, -Wq @ F), (k, Wq)])); rhs.append(np.zeros(n))
        rows.append(row([(k, Wr @ H)])); rhs.append(Wr @ zs[k])
    return np.vstack(rows), np.concatenate(rhs)


# ---------- unscented transform ----------

def sigma_points(mu, P, kappa):
    """2n + 1 points mu, mu +- sqrt(n + kappa) L_i with weights kappa/(n + kappa) and 1/(2(n + kappa)), L L^T = P."""
    n = len(mu)
    L = np.linalg.cholesky((n + kappa) * P)
    X = np.vstack([mu, mu + L.T, mu - L.T])
    w = np.full(2 * n + 1, 0.5 / (n + kappa))
    w[0] = kappa / (n + kappa)
    return X, w


def ukf_update(x, P, z, h, R, kappa=2.0):
    """Gaussian update with the moments of h(x) from sigma points instead of a Jacobian (statistical linearisation)."""
    X, w = sigma_points(x, P, kappa)
    Z = np.array([h(xi) for xi in X])
    zm = w @ Z
    dX, dZ = X - x, Z - zm
    S = (w[:, None] * dZ).T @ dZ + R
    C = (w[:, None] * dX).T @ dZ
    K = C @ np.linalg.inv(S)
    return x + K @ (z - zm), P - K @ S @ K.T


# ---------- particles ----------

def ess(w):
    """Effective sample size 1 / sum w_i^2 of normalised weights: N for equal weights, 1 when one particle has all."""
    w = np.asarray(w) / np.sum(w)
    return 1.0 / np.sum(w**2)


def systematic_resample(w, rng):
    """Madow's systematic resampling (Barfoot, section 4.2.8): one uniform draw, M equally spaced pointers.
    Returns the indices of the chosen particles. A particle of weight w gets floor(M w) or ceil(M w) copies."""
    M = len(w)
    c = np.cumsum(w) / np.sum(w)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(M)) / M, side="right")


# ---------- consistency ----------

def nees(e, P):
    """Normalised estimation error squared e^T P^-1 e (Barfoot eq. 5.11). Works on stacks (..., n) and (..., n, n)."""
    e = np.asarray(e)
    return np.einsum("...i,...i->...", e, np.linalg.solve(P, e[..., None])[..., 0])


# ---------- error-state EKF for attitude ----------
# Nominal state (R_WB, b_g, b_a); error state dx = (dtheta, db_g, db_a), 9 x 1, covariance P (9 x 9).

def att_predict(R, bg, P, w_meas, dt, q):
    """Integrate the gyro into the nominal attitude and propagate the error covariance (Sola eq. 270, attitude rows).
    q = (sigma_g per sample in rad/s, bias random walk density of gyro, of accelerometer)."""
    phi = (w_meas - bg) * dt
    Rn = R @ rotvec_to_R(phi)
    F = np.eye(9)
    F[:3, :3] = rotvec_to_R(-phi)                       # eq-esekf-F: Exp(-(w - b_g) dt)
    F[:3, 3:6] = -dt * np.eye(3)                        # Euler form; exact is -J_r(phi) dt, off by |phi| dt / 2
    sg, rwg, rwa = q
    Qd = np.diag([(sg * dt) ** 2] * 3 + [rwg**2 * dt] * 3 + [rwa**2 * dt] * 3)
    return Rn, F @ P @ F.T + Qd


def att_update(R, bg, ba, P, f_meas, sigma_f, g=9.81):
    """Accelerometer as a gravity sensor: f = R^T (0, 0, g) + b_a + n (eq-gravity-meas). Returns the corrected nominal
    state, the covariance, and the normalised innovation squared."""
    gb = R.T @ np.array([0.0, 0.0, g])
    H = np.zeros((3, 9))
    H[:, :3] = hat(gb)                                  # eq-esekf-H: d(Exp(-dtheta) R^T g)/d dtheta = [R^T g]x
    H[:, 6:9] = np.eye(3)
    r = f_meas - (gb + ba)
    S = H @ P @ H.T + sigma_f**2 * np.eye(3)
    K = np.linalg.solve(S, H @ P).T
    dx = K @ r
    A = np.eye(9) - K @ H
    P = A @ P @ A.T + sigma_f**2 * K @ K.T             # Joseph form
    # inject and reset (Sola eqs. 282 to 286, with G = I)
    return R @ rotvec_to_R(dx[:3]), bg + dx[3:6], ba + dx[6:9], P, float(r @ np.linalg.solve(S, r))


def flight_noise(gyro, acc, fs, win=20):
    """Noise levels for the attitude filter measured from the IMU alone (no ground truth), over a flight.
    High-pass part: each sample minus its 0.1 s (win samples) moving mean; this is rotor vibration.
    Low-frequency part of the gravity error: the 0.1 s mean of |f| about its own mean, and its 1/e correlation time
    tau. A correlated error of std s and time tau carries the information of white noise of std s sqrt(2 tau fs)
    per sample, so sigma_f = sqrt(vib^2 + s^2 2 tau fs) (eq-sigma-f). Returns sigma_g, sigma_f and the parts."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    lo = lambda x: sw(x, win, axis=0).mean(-1)
    hp_g = gyro[win // 2: win // 2 + len(lo(gyro))] - lo(gyro)
    hp_a = acc[win // 2: win // 2 + len(lo(acc))] - lo(acc)
    d = np.linalg.norm(lo(acc), axis=1)
    d = d - d.mean()
    ac = np.correlate(d, d, "full")[len(d) - 1:]
    tau = np.argmax(ac / ac[0] < np.exp(-1)) / fs
    sg, vib, sdyn = hp_g.std(0).mean(), hp_a.std(0).mean(), d.std()
    return sg, float(np.sqrt(vib**2 + sdyn**2 * 2 * tau * fs)), dict(vib=vib, sdyn=sdyn, tau=tau)


def run_attitude(t, gyro, acc, R0, bg0, P0, q, sigma_f, predict=att_predict, update=att_update):
    """Run the error-state EKF over IMU samples; predict and update can be replaced (exercise.py does).
    Returns the attitude after each sample (N, 3, 3), the attitude covariance blocks (N, 3, 3) and the NIS (N,)."""
    R, bg, ba, P = R0.copy(), bg0.copy(), np.zeros(3), P0.copy()
    Rs, Ps, nis = np.empty((len(t), 3, 3)), np.empty((len(t), 3, 3)), np.empty(len(t))
    for k in range(len(t)):
        if k > 0:
            R, P = predict(R, bg, P, gyro[k - 1], t[k] - t[k - 1], q)
        R, bg, ba, P, nis[k] = update(R, bg, ba, P, acc[k], sigma_f)
        Rs[k], Ps[k] = R, P[:3, :3]
    return Rs, Ps, nis


def attitude_error(R_est, R_true):
    """dtheta with R_true = R_est Exp(dtheta), for stacks of rotations."""
    return np.array([R_to_rotvec(a.T @ b) for a, b in zip(R_est, R_true)])
