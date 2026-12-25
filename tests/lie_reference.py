"""An independent reference for slamfoundry.core.lie: every quantity from its definition, in mpmath at 50 digits.

Nothing here uses a closed form from the code under test:
- Exp(tau) = expm(hat(tau)), mpmath's matrix exponential (Taylor with scaling and squaring);
- Log is checked against the tangent that generated the element (an exact float64 input), so no matrix log is needed;
- ad(tau) column i = vee([hat(tau), hat(e_i)]), the Lie bracket;
- Ad(X) column i = vee(X hat(e_i) X^-1), the definition [@sola2018micro, p. 7, eq. 31];
- Jl(tau) = sum ad^n / (n+1)!, Jr(tau) = sum (-ad)^n / (n+1)! [@barfoot2026state, pdf p. 318, eq. 8.82], to 1e-55;
- inverses by mpmath's LU at 50 digits.
Its own error floor is about 1e-45 (50 digits less the series' cancellation, at most 10^5 for |ad| <= 2 pi + 2), far
below the 1e-13 bound under test.

Used by tests/test_core_lie.py (a few hundred samples) and tools/lie_precision.py (the pre-registered 10^4 sweep)."""
import mpmath as mp
import numpy as np

mp.mp.dps = 50

# group name -> (tangent dimension, matrix size, hat as a function of a list of mpf)
def _hat_so3(t):
    x, y, z = t
    return mp.matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _embed(n, blocks):
    M = mp.zeros(n, n)
    for (i, j), B in blocks.items():
        for a in range(B.rows):
            for b in range(B.cols):
                M[i + a, j + b] = B[a, b]
    return M


def _col(v):
    return mp.matrix([[x] for x in v])


HAT = {
    "SO(3)": (3, 3, _hat_so3),
    "SE(3)": (6, 4, lambda t: _embed(4, {(0, 0): _hat_so3(t[3:6]), (0, 3): _col(t[:3])})),
    "Sim(3)": (7, 4, lambda t: _embed(4, {(0, 0): _hat_so3(t[3:6]) + t[6] * mp.eye(3), (0, 3): _col(t[:3])})),
    "SE(2)": (3, 3, lambda t: mp.matrix([[0, -t[2], t[0]], [t[2], 0, t[1]], [0, 0, 0]])),
    "SE_2(3)": (9, 5, lambda t: _embed(5, {(0, 0): _hat_so3(t[6:9]), (0, 3): _col(t[:3]), (0, 4): _col(t[3:6])})),
}


def _basis(G):
    dim, n, hat = HAT[G]
    out = []
    for i in range(dim):
        e = [mp.mpf(0)] * dim
        e[i] = mp.mpf(1)
        out.append(hat(e))
    return out


def _vee(G, M):
    """Solve M = sum c_i hat(e_i) for c: each generator has a distinguishing entry, found once from the basis."""
    dim, n, hat = HAT[G]
    out = []
    for E in _basis(G):
        # first entry where this generator is the only nonzero one with value +-1
        for a in range(n):
            for b in range(n):
                if E[a, b] != 0 and sum(1 for F in _basis(G) if F[a, b] != 0) == 1:
                    out.append(M[a, b] / E[a, b])
                    break
            else:
                continue
            break
    return out


def _mp(v):
    return [mp.mpf(float(x)) for x in np.asarray(v, float).ravel()]


def _np(M):
    return np.array([[float(M[i, j]) for j in range(M.cols)] for i in range(M.rows)])


def _mp_mat(M):
    M = np.asarray(M, float)
    return mp.matrix([[mp.mpf(float(x)) for x in row] for row in M])


def exp(G, tau):
    return _np(mp.expm(HAT[G][2](_mp(tau))))


def exp_mp(G, tau):
    return mp.expm(HAT[G][2](_mp(tau)))


def ad(G, tau):
    dim, n, hat = HAT[G]
    X = hat(_mp(tau))
    A = mp.zeros(dim, dim)
    for i, E in enumerate(_basis(G)):
        c = _vee(G, X * E - E * X)
        for k in range(dim):
            A[k, i] = c[k]
    return A


def Ad(G, tau):
    """Ad of X = Exp(tau), with X from expm at 50 digits."""
    dim, n, hat = HAT[G]
    X = exp_mp(G, tau)
    Xi = mp.inverse(X)
    A = mp.zeros(dim, dim)
    for i, E in enumerate(_basis(G)):
        c = _vee(G, X * E * Xi)
        for k in range(dim):
            A[k, i] = c[k]
    return _np(A)


def _jac(G, tau, sign):
    a = ad(G, tau) * sign
    dim = a.rows
    out = mp.eye(dim)
    term = mp.eye(dim)
    for n in range(1, 400):
        term = term * a / (n + 1)
        out += term
        if mp.mnorm(term, 1) < mp.mpf(10) ** -55:
            return out
    raise ValueError("reference series did not converge")


def jacobians(G, tau):
    """Jl, Jr, Jl^-1, Jr^-1 at tau, each as float64 rounded from 50 digits."""
    Jl, Jr = _jac(G, tau, 1), _jac(G, tau, -1)
    return {"jl": _np(Jl), "jr": _np(Jr), "jl_inv": _np(mp.inverse(Jl)), "jr_inv": _np(mp.inverse(Jr))}


def sample(G, n, seed):
    """n tangents whose rotation angle sweeps [1e-12, pi - 1e-6] log-uniformly (SE(2): the signed angle), with random
    axes, translations ~ N(0, 2^2) and Sim(3) log-scale sigma: half log-uniform in [1e-12, 1] with random sign, half
    uniform in [-1, 1]. The rotation part has |theta| < pi, so Log(Exp(tau)) = tau exactly in real arithmetic."""
    rng = np.random.default_rng(seed)
    th = np.exp(rng.uniform(np.log(1e-12), np.log(np.pi - 1e-6), n))
    dim = HAT[G][0]
    if G == "SE(2)":
        return np.c_[rng.normal(0, 2, (n, 2)), th * rng.choice([-1, 1], n)]
    ax = rng.normal(size=(n, 3))
    w = th[:, None] * ax / np.linalg.norm(ax, axis=1, keepdims=True)
    if G == "SO(3)":
        return w
    lead = {"SE(3)": 3, "Sim(3)": 3, "SE_2(3)": 6}[G]
    out = np.c_[rng.normal(0, 2, (n, lead)), w]
    if G == "Sim(3)":
        sig = np.where(np.arange(n) % 2 == 0, np.exp(rng.uniform(np.log(1e-12), 0, n)) * rng.choice([-1, 1], n),
                       rng.uniform(-1, 1, n))
        out = np.c_[out, sig]
    return out


ROT = {"SO(3)": slice(0, 3), "SE(3)": slice(3, 6), "Sim(3)": slice(3, 6), "SE(2)": slice(2, 3),
       "SE_2(3)": slice(6, 9)}


def rel(a, b):
    """Relative error in the Frobenius (or vector 2-) norm: ||a - b|| / ||b||."""
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def errors(L, G, tau):
    """Relative error of every function of group G in module L at one tangent tau, against the reference.
    Besides exp, 'exp-skew' is the error of the skew part of the rotation block, vee(R - R^T)/2 = sin(th) a: the
    Frobenius norm of R is about sqrt(3) whatever the angle, so it cannot see a small-angle error that this does. Its
    numerator discounts the float64 floor of the entries it is read from (see the comment)."""
    grp = getattr(L, {"SO(3)": "SO3", "SE(3)": "SE3", "Sim(3)": "Sim3", "SE(2)": "SE2", "SE_2(3)": "SE23"}[G])
    X_ref = exp(G, tau)
    X = grp.exp(tau)
    out = {"exp": rel(X, X_ref)}
    if G != "SE(2)":
        # Floor: a float64 entry holds its value to eps/2 |entry|, and R's entries are sums of three rounded terms. Near
        # pi the skew part (~sin th) shares its entries with a symmetric part of size ~1, so no float64 R holds it
        # better than ~eps |offdiag R|. The metric is the error beyond 4 eps |offdiag R|, relative to the skew part.
        sk = lambda M: M[:3, :3] - M[:3, :3].T
        off = X_ref[:3, :3] - np.diag(np.diag(X_ref[:3, :3]))
        excess = max(np.linalg.norm(sk(X) - sk(X_ref)) - 4 * 2**-52 * np.linalg.norm(off), 0.0)
        out["exp-skew"] = float(excess / np.linalg.norm(sk(X_ref)))
    else:
        out["exp-skew"] = abs(X[1, 0] - X_ref[1, 0]) / abs(X_ref[1, 0])
    lg = grp.log(X_ref)                                       # X_ref is tau's element rounded once to float64
    out["log"] = rel(lg, tau)
    rot = ROT[G]                                              # the rotation block on its own: next to |rho| ~ 2 a
    out["log-rot"] = rel(lg[rot], tau[rot])                   # 1e-12 rad rotation is invisible in the full norm
    out["Ad"] = rel(grp.Ad(X_ref), Ad(G, tau))
    J = jacobians(G, tau)
    for k in ("jl", "jr", "jl_inv", "jr_inv"):
        out[k] = rel(getattr(grp, k)(tau), J[k])
    return out
