"""Consistency of an estimator's covariance (chapter 32): NEES and NIS with chi-square bounds and the smallest
inflation a test can detect, the exact expected NEES of a linear filter whose model is wrong, recovery of marginal
covariances from the Cholesky factor of a solved graph, and an MSCKF run that keeps the velocity covariance.

Conventions: the error is e = x_est - x_true (Barfoot's e_hat, eq. 5.9); the covariance P is the estimator's own.
A graph's information matrix is H = R^T R with R upper triangular (Kaess and Dellaert, eq. 3).
"""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import chi2
from ..estimation.filters import nees            # e^T P^-1 e on stacks, chapter 04 (Barfoot eq. 5.11)


def nis(nu, S):
    """Normalised innovation squared nu^T S^-1 nu (Barfoot eq. 5.14): the same formula as nees, on an innovation."""
    return nees(nu, S)


def band(n, d, p=0.95):
    """Two-sided band, probability p, on the MEAN of n independent NEES values of dimension d: the sum is chi2(n d)
    (Barfoot eq. 5.13), so the mean lies in chi2.ppf((1 -+ p) / 2, n d) / n. # eq-nees-band"""
    a = (1 - p) / 2
    lo, hi = chi2.ppf([a, 1 - a], n * d)
    return lo / n, hi / n


def mde(n, d, p=0.95, power=0.8):
    """Smallest variance factor lambda the band of `band(n, d, p)` detects with the given power, when the true error
    covariance is lambda P: the mean NEES is then lambda chi2(n d) / n, so it leaves the top of the band with
    probability `power` once lambda >= hi / chi2.ppf(1 - power, n d), and the bottom once
    lambda <= lo / chi2.ppf(power, n d). Returns (overconfident factor > 1, over-conservative factor < 1). # eq-nees-mde"""
    a = (1 - p) / 2
    k = n * d
    return chi2.ppf(1 - a, k) / chi2.ppf(1 - power, k), chi2.ppf(a, k) / chi2.ppf(power, k)


def gauge_info(P, N, P0, N0):
    """How much information an estimator has gained along directions that its sensors cannot measure: the largest eigenvalue of
    G0^-1/2 G G0^-1/2 with G = N^T P^-1 N. P is the covariance of the newest state and N (d, k) the unmeasurable directions at the
    point where that state is linearised; P0 and N0 are those of the start. For an inertial camera they are the position and the
    yaw (vio.null_basis). At most 1 for a consistent estimator; above 1 it claims to know what it never saw, whatever its NEES
    says: a start with a small covariance hides the fault from both. # eq-gauge-info"""
    return float(eigh(N.T @ np.linalg.solve(P, N), N0.T @ np.linalg.solve(P0, N0), eigvals_only=True)[-1])


# ---------------- the exact expected NEES of a linear Kalman filter with a wrong model ----------------

def expected_nees(F, H, Q, R, P0, A, C, Qt, Rt, T, S0, mu0, xhat0, measure):
    """A Kalman filter with model (F, H, Q, R, P0) runs on a truth y_k = A y_{k-1} + w, w ~ N(0, Qt), measured as
    z = C y + n, n ~ N(0, Rt), at the steps where measure[k] is True; T maps the truth to the filter's state.
    The stacked vector s = (x_hat, y) is linear and Gaussian, so its mean and covariance propagate exactly:
        predict  s <- diag(F, A) s + (0, w)
        update   x_hat <- (I - K H) x_hat + K C y + K n          (K from the model, not the truth)
    and the error e = x_hat - T y has mean m and covariance Sigma, so E[NEES] = tr(P^-1 Sigma) + m^T P^-1 m.
    # eq-nees-expected
    y_0 ~ N(mu0, S0); x_hat_0 is fixed. Returns per step: the filter's P, the true error covariance Sigma, the error
    mean m, E[NEES], and E[NIS] at the measured steps (NaN elsewhere)."""
    n, m_ = len(xhat0), len(mu0)
    E = np.hstack([np.eye(n), -T])
    mu = np.r_[xhat0, mu0]
    S = np.zeros((n + m_, n + m_))
    S[n:, n:] = S0
    P = P0.copy()
    Ad = np.block([[F, np.zeros((n, m_))], [np.zeros((m_, n)), A]])
    Wq = np.zeros_like(S)
    Wq[n:, n:] = Qt
    out = {"P": [], "Sigma": [], "m": [], "nees": [], "nis": []}
    for k, meas in enumerate(measure):
        if k > 0:
            mu, S, P = Ad @ mu, Ad @ S @ Ad.T + Wq, F @ P @ F.T + Q
        nis_k = np.nan
        if meas:
            Sm = H @ P @ H.T + R
            K = np.linalg.solve(Sm, H @ P).T
            # innovation z - H x_hat = C y + n - H x_hat: true covariance from the joint, the filter's is Sm
            G = np.hstack([-H, C])
            nu_m, nu_S = G @ mu, G @ S @ G.T + Rt
            nis_k = np.trace(np.linalg.solve(Sm, nu_S)) + nu_m @ np.linalg.solve(Sm, nu_m)
            U = np.block([[np.eye(n) - K @ H, K @ C], [np.zeros((m_, n)), np.eye(m_)]])
            Kn = np.vstack([K, np.zeros((m_, len(Rt)))])
            mu, S = U @ mu, U @ S @ U.T + Kn @ Rt @ Kn.T
            IKH = np.eye(n) - K @ H
            P = IKH @ P @ IKH.T + K @ R @ K.T          # Joseph form (chapter 04)
        Sig, me = E @ S @ E.T, E @ mu
        out["P"].append(P); out["Sigma"].append(Sig); out["m"].append(me)
        out["nees"].append(np.trace(np.linalg.solve(P, Sig)) + me @ np.linalg.solve(P, me))
        out["nis"].append(nis_k)
    return {k: np.array(v) for k, v in out.items()}


# ---------------- marginal covariances from the Cholesky factor ----------------

def cov_from_factor(R):
    """Entries of Sigma = (R^T R)^-1 on the pattern of the upper-triangular factor R (sparse), and nothing else
    (Kaess and Dellaert, eqs. 6 and 7, after Golub and Plemmons). Rows are processed from the last to the first;
    row i needs Sigma on J x J, J the columns right of i where row i of R is nonzero, and those entries lie on the
    pattern because J is a clique of the filled graph, so they were computed earlier: # eq-cov-recursion
        sigma_ij = -(1 / r_ii) sum_{k in J} r_ik sigma_kj                 for j in J
        sigma_ii =  (1 / r_ii) (1 / r_ii - sum_{k in J} r_ik sigma_ki)
    The closure holds for the symbolic fill; H and R are stored without their exact zeros, so a hole can appear, and
    off_pattern fills it by the same recursion. Returns an n x n array, NaN where nothing was needed. ponytail: dense storage for the n^2 slots, written only on the
    pattern; a dict of rows is the upgrade when n^2 floats no longer fit."""
    R = R.tocsr()
    n = R.shape[0]
    Sg = np.full((n, n), np.nan)
    for i in range(n - 1, -1, -1):
        cols, vals = R.indices[R.indptr[i]:R.indptr[i + 1]], R.data[R.indptr[i]:R.indptr[i + 1]]
        rii = vals[cols == i][0]
        J, r = cols[cols > i], vals[cols > i]
        if len(J):
            B = Sg[np.ix_(J, J)]
            if np.isnan(B).any():
                # the closure holds for the symbolic fill; an exact zero in H or in R (both are stored without
                # their zeros) leaves holes, which the same recursion fills (chapter 32 ledger, smoke run 2)
                for a, c in zip(*np.nonzero(np.isnan(B))):
                    off_pattern(Sg, R, J[a], J[c])
                B = Sg[np.ix_(J, J)]
            off = -(r @ B) / rii
            Sg[i, J] = off
            Sg[J, i] = off
            Sg[i, i] = (1.0 / rii - r @ off) / rii
        else:
            Sg[i, i] = 1.0 / rii ** 2
    return Sg


def sqrt_factor(H):
    """Upper-triangular R with R^T R = H[p][:, p], and the fill-reducing order p (SuperLU's minimum degree on
    H + H^T, the ordering opt._solve uses). With symmetric mode and no off-diagonal pivoting the factor of an SPD
    matrix is L U with U = D L^T, so R = D^(-1/2) U."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    H = sp.csc_matrix(H)
    p = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).perm_c
    order = np.argsort(p)                                  # perm_c maps column j to position p[j]
    lu = splu(H[order][:, order].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0,
              options=dict(SymmetricMode=True))
    if not (np.array_equal(lu.perm_r, np.arange(H.shape[0])) and np.array_equal(lu.perm_c, np.arange(H.shape[0]))):
        raise ValueError("SuperLU pivoted: the factor is not the Cholesky factor")
    U = lu.U.tocsr()
    d = U.diagonal()
    if (d <= 0).any():
        raise ValueError("H is not positive definite")
    return sp.diags(1.0 / np.sqrt(d)) @ U, order


def off_pattern(Sg, R, i, l):
    """One entry sigma_il off the pattern, by the same row recursion (Kaess and Dellaert, pdf p. 3: entries where R is
    zero "can easily be calculated" the same way): sigma_il = -(1 / r_ii) sum_{j in J(i)} r_ij sigma_jl, recursing
    into any sigma_jl not yet known. Writes into Sg (both triangles) and returns the value."""
    if not np.isnan(Sg[i, l]):
        return Sg[i, l]
    if i > l:
        return off_pattern(Sg, R, l, i)
    cols, vals = R.indices[R.indptr[i]:R.indptr[i + 1]], R.data[R.indptr[i]:R.indptr[i + 1]]
    rii = vals[cols == i][0]
    J, r = cols[cols > i], vals[cols > i]
    v = -sum(rj * off_pattern(Sg, R, j, l) for j, rj in zip(J, r)) / rii
    Sg[i, l] = Sg[l, i] = v
    return v


def marginals(H, blocks, dim):
    """Diagonal blocks (dim x dim) of H^-1 for the variables in blocks, from the sparse factor and cov_from_factor:
    the sparse alternative to opt.marginal_cov's column solves. A block can have entries off the pattern when H holds
    exact zeros inside it (a pose seen by one factor with a diagonal noise model); those come from off_pattern.
    Returns (list of blocks, number of entries on the pattern, number computed off it)."""
    Rf, order = sqrt_factor(H)
    Rf = Rf.tocsr()
    Sg = cov_from_factor(Rf)
    n_on = int(np.isfinite(Sg).sum())
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))                    # variable v sits at row pos[v] of the factor
    out = []
    for b in blocks:
        ix = pos[np.arange(b * dim, (b + 1) * dim)]
        for a in ix:
            for c in ix:
                off_pattern(Sg, Rf, a, c)
        out.append(Sg[np.ix_(ix, ix)])
    return out, n_on, int(np.isfinite(Sg).sum()) - n_on


# ---------------- an MSCKF run that keeps the IMU-state covariance ----------------

def run_msckf_cov(frames, cam, x0, P0, imu, noise, n_clones=10, fej=True):
    """slamfoundry.vio.run_msckf, keeping the 15 x 15 IMU-state covariance (theta, p, v, b_g, b_a) at every frame instead
    of the 6 x 6 pose block, so the velocity NEES can be computed. ponytail: a copy of run_msckf's loop because that
    function returns P[:6, :6] only; fold into vio when that module may change."""
    from ..estimation.vio import Filter, imu_steps
    t_imu, gyro, acc = imu
    f = Filter(x0, P0, noise, cam, n_clones, fej)
    ts, xs, Ps = [], [], []
    for n_, (t, ids, z) in enumerate(frames):
        for s in imu_steps(t_imu, gyro, acc, ts[-1], t) if ts else ():
            f.propagate_interval(*s)
        f.camera(n_, ids, z)
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:15, :15].copy())
    return np.array(ts), xs, np.array(Ps)
