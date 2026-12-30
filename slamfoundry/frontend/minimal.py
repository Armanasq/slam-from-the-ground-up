"""Minimal solvers: the relative pose of two calibrated cameras from five matches and the pose of one camera from three known points, each
for many samples at once, and a RANSAC driver around each.

Conventions as in slamfoundry.twoview: x are normalised coordinates, T_12 maps camera-2 coordinates into camera 1, E = [t]x R and
x_1^T E x_2 = 0. For a known map X are points in the world and the pose is T_CW, X_C = R X_W + t.

Why fewer matches: RANSAC needs a sample without a wrong match, and that takes about w^-5 samples of five against w^-8 of eight
when a fraction w is right. Five points also determine E where eight do not: on a plane the eight equations have rank six. The price is
that five matches fit something in any pair of images, related or not, so the drivers here ask whether chance would do as well
(false_alarms) before they answer.
"""
import itertools
import warnings
import numpy as np
from ..core.pose import hat, make_T
from ..optim.opt import L2, cauchy, solve
from . import twoview as tv, vo


def _h(x):
    return np.concatenate([x, np.ones((*x.shape[:-1], 1))], -1)


# ---------------------------------------------------------------- polynomials in the four coefficients of E

# E = x E0 + y E1 + z E2 + w E3. Cubic monomials with the pure cubics in x, y, z first, then those with w: for w = 1 the last ten
# are x^2, xy, xz, y^2, yz, z^2, x, y, z, 1. A product of a quadratic monomial and one variable lands in one of the 20.
_M2 = list(itertools.combinations_with_replacement(range(4), 2))
_M3 = sorted(itertools.combinations_with_replacement(range(4), 3), key=lambda m: (m.count(3), m))
_I, _J = np.array(_M2).T
_PUT = np.zeros((20, 40))
for (_a, _m), _k in itertools.product(enumerate(_M2), range(4)):
    _PUT[_M3.index(tuple(sorted((*_m, _k)))), 4 * _a + _k] = 1
_M3 = np.array(_M3)
_BY_X = np.array([_M3.tolist().index(sorted([0, *m[:2]])) for m in _M3[10:].tolist()])      # x times each of the last ten (w = 1)


def _quadratic(P):
    """(S, 4, 4, ...) coefficients of c_i c_j to the ten of _M2."""
    return P[:, _I, _J] + np.where((_I != _J).reshape(1, 10, *[1] * (P.ndim - 3)), P[:, _J, _I], 0)


def _essential_cubics(N):
    """The ten cubic equations 2 E E^T E - tr(E E^T) E = 0 and det E = 0 for E = sum c_k N[:, k], as (S, 10, 20) coefficients of _M3."""
    S = len(N)
    rows = N.reshape(S, 12, 3)
    Q = _quadratic((rows @ rows.swapaxes(1, 2)).reshape(S, 4, 3, 4, 3).swapaxes(2, 3))                 # E E^T, (S, 10, 3, 3)
    Q = Q - 0.5 * np.trace(Q, axis1=2, axis2=3)[..., None, None] * np.eye(3)
    C = (Q.reshape(S, 30, 3) @ N.swapaxes(1, 2).reshape(S, 3, 12)).reshape(S, 10, 3, 4, 3)           # times E
    D = _quadratic(np.cross(N[:, :, None, 0], N[:, None, :, 1])) @ N[:, :, 2].swapaxes(1, 2)          # (row 0 x row 1) . row 2
    A = np.concatenate([C.transpose(0, 1, 3, 2, 4).reshape(S, 40, 9), D.reshape(S, 40, 1)], 2)
    return (_PUT @ A).swapaxes(1, 2)


def _cubic_values(c):
    """The 20 monomials of _M3 at c (M, 4), and their derivatives by c, (M, 20, 4)."""
    f = c[:, _M3]                                                                          # (M, 20, 3)
    d = f[..., [1, 0, 0]] * f[..., [2, 2, 1]]                                                # the product of the other two
    J = np.zeros((len(c), 20, 4))
    for k in range(3):
        J[:, np.arange(20), _M3[:, k]] += d[..., k]
    return f.prod(-1), J


# ---------------------------------------------------------------- five points

def five_point(x1, x2):
    """Every essential matrix through five matches, for S samples at once: x1, x2 (S, 5, 2) or one sample (5, 2). Returns E (M, 3, 3) of unit norm
    and the sample (M,) each belongs to: 0 to 10 per sample, about four on average, in no order. All five matches satisfy x_1^T E x_2 = 0 and E
    satisfies its own two constraints to rounding.

    The five equations leave E = x E0 + y E1 + z E2 + w E3 (Nister 2004). Its ten cubic constraints, with w = 1, express every cubic
    monomial by the ten lower ones, so multiplying by x is a 10 x 10 matrix whose eigenvectors hold the solutions (Stewenius, Engels and
    Nister 2006). Gauss-Newton steps on the cubics then remove what elimination and eigenvalues lost.

    Points of one plane are no special case for the solver, but a plane seen twice has two poses that explain it entirely unless some
    points are nearer to camera 1 and others to camera 2 (Nister, sec. 4). Both are among the solutions; twoview.decompose_homography
    gives the pair in closed form.
    Without translation any t fits, so there are infinitely many: what comes back then has the right rotation and an arbitrary t, or is empty. A sample
    that repeats a match has too few equations and gives nothing. The solver does not test for points behind a camera."""
    x1, x2 = np.asarray(x1, float).reshape(-1, 5, 2), np.asarray(x2, float).reshape(-1, 5, 2)
    A = (_h(x1)[..., None] * _h(x2)[..., None, :]).reshape(-1, 5, 9)
    A = A / np.linalg.norm(A, axis=2, keepdims=True)
    Q, R = np.linalg.qr(A.swapaxes(1, 2), "complete")
    s = np.flatnonzero(np.abs(R[:, range(5), range(5)]).min(1) > 1e-12)                          # five independent equations
    N = Q[s, :, 5:].swapaxes(1, 2).reshape(-1, 4, 3, 3)
    C = _essential_cubics(N)
    try:
        B = np.linalg.solve(C[:, :, :10], C[:, :, 10:])
    except np.linalg.LinAlgError:                                                              # one pivot is exactly zero: leave that sample out
        ok = np.linalg.slogdet(C[:, :, :10])[0] != 0
        s, N, C = s[ok], N[ok], C[ok]
        B = np.linalg.solve(C[:, :, :10], C[:, :, 10:])
    M = np.zeros((len(B), 10, 10))
    cubic = _BY_X < 10
    M[:, cubic] = -B[:, _BY_X[cubic]]
    M[:, ~cubic, _BY_X[~cubic] - 10] = 1
    lam, V = np.linalg.eig(M)
    # a double root comes out as a complex pair about sqrt(eps) apart: one of the two is tried, and the residual below decides
    k, j = np.nonzero((lam.imag >= 0) & (np.abs(lam.imag) <= 1e-4 * (1 + np.abs(lam))))
    c = V[k, 6:, j]                                                                        # x, y, z and 1, times a common factor
    c = (c / np.take_along_axis(c, np.abs(c).argmax(1)[:, None], 1)).real                   # the factor may be complex
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    s, N, C = s[k], N[k], C[k]
    off, todo = np.full(len(c), np.inf), np.arange(len(c))
    for step in range(11):                                                                 # two steps do, more after an ill-conditioned elimination
        m, J = _cubic_values(c[todo])
        r, J = (C[todo] @ m[..., None])[..., 0], C[todo] @ J
        off[todo] = np.abs(r).max(1)
        if step == 10:
            break
        H = J.swapaxes(1, 2) @ J + c[todo, :, None] * c[todo, None] + 1e-15 * np.eye(4)      # along c nothing changes: hold the norm
        c[todo] -= np.linalg.solve(H, (r[:, None] @ J)[:, 0, :, None])[..., 0]
        c[todo] /= np.linalg.norm(c[todo], axis=1, keepdims=True)
        todo = todo[off[todo] > 1e-15]                                                      # the others have had one step more than they needed
        if not len(todo):
            break
    ok = off < 1e-14                                                                       # what does not converge was a complex pair
    return np.einsum("mk,mkij->mij", c[ok], N[ok]), s[ok]


# ---------------------------------------------------------------- three points

def _real_root(c):
    """One real root of each cubic c0 g^3 + c1 g^2 + c2 g + c3, (S, 4): the one farthest from the mean of the three, which is never
    the worst conditioned."""
    b, p, q = c[:, 1] / (3 * c[:, 0]), c[:, 2] / c[:, 0], c[:, 3] / c[:, 0]
    p, q = p / 3 - b * b, b ** 3 - 0.5 * b * p + 0.5 * q                                      # g = y - b: y^3 + 3 p y + 2 q = 0
    disc = q * q + p ** 3
    u = -np.sign(q + (q == 0)) * np.cbrt(np.abs(q) + np.sqrt(np.maximum(disc, 0)))
    r = np.sqrt(np.maximum(-p, 0))
    three = -np.sign(q + (q == 0)) * 2 * r * np.cos(np.arccos(np.clip(np.abs(q) / np.where(r > 0, r, 1) ** 3, 0, 1)) / 3)
    g = np.where(disc > 0, u - p / np.where(u != 0, u, 1), three) - b
    for _ in range(2):
        f, d = ((c[:, 0] * g + c[:, 1]) * g + c[:, 2]) * g + c[:, 3], (3 * c[:, 0] * g + 2 * c[:, 1]) * g + c[:, 2]
        g = g - np.where(d != 0, f / np.where(d != 0, d, 1), 0)
    return g


def p3p(x, X):
    """Every pose of a camera that sees three known points where it sees them, for S samples at once: x (S, 3, 2) normalised, X (S, 3, 3)
    in the world, or one sample. Returns T_CW (M, 4, 4) and the sample (M,) each belongs to: at most four per sample, all with the three points
    in front of the camera. A fourth point picks the right one.

    Follows Persson and Nordberg (Lambda Twist, 2018). The distances d of the points along their unit rays satisfy
    d_i^2 + d_j^2 - 2 b_ij d_i d_j = |X_i - X_j|^2. Two combinations of the three equations have no constant term. In the pencil of the
    two there is a pair of planes, found from one root of a cubic; each plane cuts one cone in two lines, and a line gives d up to scale.
    Gauss-Newton on the three equations then removes the rounding. Unlike them this uses the two null directions of a plane as its basis, so that no division can fail.

    Three points on a line leave the turn about that line free, and three on one ray leave a distance free: such samples give nothing.
    Near the cylinder through the three points around their circumcentre two solutions meet, and a small error in x moves the pose far."""
    x, X = np.asarray(x, float).reshape(-1, 3, 2), np.asarray(X, float).reshape(-1, 3, 3)
    y = _h(x)
    y /= np.linalg.norm(y, axis=2, keepdims=True)
    side = X[:, [0, 0, 1]] - X[:, [1, 2, 2]]                                                  # 01, 02, 12
    a = (side ** 2).sum(2)
    size = np.sqrt(a.max(1))
    normal = np.cross(side[:, 0], side[:, 1])
    s = np.flatnonzero((np.linalg.norm(normal, axis=1) > 1e-9 * size ** 2) & (np.abs(np.linalg.det(y)) > 1e-14))
    y, a, side, normal, size = y[s], a[s] / size[s, None] ** 2, side[s], normal[s], size[s]
    b = np.stack([(y[:, i] * y[:, j]).sum(1) for i, j in ((0, 1), (0, 2), (1, 2))], 1)
    M = np.zeros((len(s), 3, 3, 3))
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        M[:, k, i, i] = M[:, k, j, j] = 1
        M[:, k, i, j] = M[:, k, j, i] = -b[:, k]
    a_ = a[:, :, None, None]
    D1, D2 = M[:, 0] * a_[:, 2] - M[:, 2] * a_[:, 0], M[:, 1] * a_[:, 2] - M[:, 2] * a_[:, 1]
    # det(D1 + g D2) from its values at 0, 1, -1 and infinity
    d0, d1, d_1, d3 = (np.linalg.det(D) for D in (D1, D1 + D2, D1 - D2, D2))
    c2 = 0.5 * (d1 + d_1) - d0
    c = np.stack([d3, c2, 0.5 * (d1 - d_1) - d3, d0], 1)
    turn = np.abs(c[:, 0]) < np.abs(c[:, 3])                                                 # solve for 1 / g where that is the better cubic
    c = np.where(turn[:, None], c[:, ::-1], c)
    ok = c[:, 0] != 0
    g = np.zeros(len(c))
    g[ok] = _real_root(c[ok])
    g = g[:, None, None]
    D0 = np.where(turn[:, None, None], g * D1 + D2, D1 + g * D2)
    w, V = np.linalg.eigh(D0)                                                                # ascending: one below zero, one near it, one above
    lo, hi = np.sqrt(np.maximum(-w[:, 0], 0))[:, None], np.sqrt(np.maximum(w[:, 2], 0))[:, None]
    n = V[:, :, 1]                                                                           # the line both planes share
    d, t = [], []
    for sign in (1, -1):
        u = hi * V[:, :, 0] + sign * lo * V[:, :, 2]
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
        B = np.stack([u, n], 2)
        F = np.stack([B.swapaxes(1, 2) @ D @ B for D in (D1, D2)], 1)                          # on this plane the two cones are the same one
        F = F[np.arange(len(F)), np.abs(F).max((2, 3)).argmax(1)]
        p, q, r = F[:, 0, 0], F[:, 0, 1], F[:, 1, 1]
        # the lines p a^2 + 2 q a b + r b^2 = 0, a double one also when rounding has made the root slightly imaginary
        root = q * q - p * r
        h = q + np.where(q < 0, -1, 1) * np.sqrt(np.maximum(root, 0))
        real = root > -1e-9 * (q * q + np.abs(p * r))
        for e, f in ((-h, p), (r, -h)):
            d.append(np.where(real[:, None], u * e[:, None] + n * f[:, None], np.nan))
            t.append(np.arange(len(s)))
    d, t = np.concatenate(d), np.concatenate(t)
    d = d * np.where(d.sum(1) < 0, -1, 1)[:, None]
    ok = (d > 0).all(1)
    d, t = d[ok], t[ok]
    d *= np.sqrt(a[t].sum(1) / np.einsum("mi,mij,mj->m", d, M[t].sum(1), d))[:, None]
    for _ in range(3):
        Md = np.einsum("mkij,mj->mki", M[t], d)
        r = (Md * d[:, None]).sum(2) - a[t]
        d = d - np.linalg.solve(2 * Md + 1e-300 * np.eye(3), r[..., None])[..., 0]
    r = (np.einsum("mkij,mj->mki", M[t], d) * d[:, None]).sum(2) - a[t]
    ok = (d > 0).all(1) & (np.abs(r).max(1) < 1e-13)
    d, t = d[ok] * size[t[ok], None], t[ok]
    Y = d[..., None] * y[t]
    z = np.stack([Y[:, 0] - Y[:, 1], Y[:, 0] - Y[:, 2]], 1)
    P, Q = (np.concatenate([e, np.cross(e[:, 0], e[:, 1])[:, None]], 1) for e in (z, side[t, :2]))
    T = np.tile(np.eye(4), (len(t), 1, 1))
    U, _, Vt = np.linalg.svd(np.linalg.solve(Q, P))                                              # rows: P = Q R^T
    T[:, :3, :3] = (U @ Vt).swapaxes(1, 2)
    T[:, :3, 3] = (Y - X[s[t]] @ T[:, :3, :3].swapaxes(1, 2)).mean(1)
    return T, s[t]


# ---------------------------------------------------------------- RANSAC

def false_alarms(k, n, s, models, alpha):
    """log10 of how many models with k inliers among n matches to expect if the matches had nothing to do with each other: each sample of s gives
    up to `models` models, and an unrelated match is an inlier with probability alpha: models C(n, k) C(k, s) alpha^(k - s).
    Above 0 a consensus proves nothing. The idea is Moisan and Stival's (2004), here with a fixed threshold and a measured alpha."""
    from scipy.special import gammaln
    ln_c = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)
    return float((np.log(models) + ln_c(n, k) + ln_c(k, s) + (k - s) * np.log(alpha)) / np.log(10)) if k > s else np.inf


ROUNDS = 3, 3, 20                    # steps of the final least squares, each time on the matches near the pose so far


def _keypoints(p, cell):
    """A number for each row of p, the same for rows in one cell of a grid. A corner that was detected three times counts once."""
    return np.unique(np.round(p / cell), axis=0, return_inverse=True)[1].ravel()


def _samples(n, s, m, rng):
    """At most m samples of s different indices below n, uniform. Draws with a repeated index are dropped."""
    i = rng.integers(0, n, (m, s))
    j = np.sort(i, 1)
    return i[(j[:, 1:] != j[:, :-1]).all(1)]


def _ransac(n, s, fit, count, check, p, max_iter, rng, batch=32):
    """The loop both drivers share: draw a batch, fit all its models, keep the one with most inliers, stop at eq-ransac-k. count gives an upper
    bound for each model; check, asked only where that bound beats the best so far, gives a model and its inlier mask. Returns both for the best
    model, and the samples drawn."""
    best, mask, top, k, need = None, np.zeros(n, bool), 0, 0, max_iter
    while k < min(need, max_iter):
        i = _samples(n, s, int(min(batch, np.ceil(min(need, max_iter) - k))), rng)
        k += len(i)
        models = fit(i)
        if len(models):
            c = count(models)
            for j in np.argsort(-c, kind="stable"):
                if c[j] <= top:
                    break
                model, m = check(models[j])
                if m.sum() > top:
                    best, mask, top = model, m, m.sum()
            need = tv.ransac_iterations(top / n, s, p)
    return best, mask, k


def _check(best, a, b, s, models, inliers, drawn, rng, most=-3.0):
    """Raise ValueError unless the inliers `best` are more than chance explains. a and b number the keypoints at the two ends of each match;
    a keypoint counts once. inliers(i, j) says which pairs of end i with end j fit the model: asked for pairs that do not belong together it
    gives the share that fits by chance."""
    k, n = (min(len(np.unique(a[m])), len(np.unique(b[m]))) for m in (best, slice(None)))
    log_nfa = np.inf
    if k > s:
        i, j = rng.integers(0, len(a), (2, 20 * len(a)))
        apart = (a[i] != a[j]) & (b[i] != b[j])
        m = inliers(i[apart], j[apart])
        log_nfa = false_alarms(k, n, s, models, (m.sum() + 1) / (m.size + 1))
    if log_nfa > most:
        raise ValueError(f"no pose: {k} different keypoints of {n} agree after {drawn} samples, and unrelated matches would give 10^{log_nfa:.1f} such "
                         f"consensuses by chance (at most 10^{most:.0f} is accepted)")


class RelativeProblem:
    """Signed Sampson distances (pixels) of matches in normalised coordinates, for slamfoundry.opt.solve. The state is T_12 with |t| = 1. Its
    five directions: a turn R Exp(theta) and a move of t in the plane across it."""

    def __init__(self, x1, x2, K):
        self.K1 = np.linalg.inv(K)
        self.h1, self.h2 = _h(x1) @ K.T, _h(x2) @ K.T

    def _lines(self, E):
        F = self.K1.T @ E @ self.K1
        l1 = self.h2 @ F.T
        return (self.h1 * l1).sum(1), l1[:, :2], (self.h1 @ F)[:, :2]

    def residual(self, T):
        e, l1, l2 = self._lines(hat(T[:3, 3]) @ T[:3, :3])
        return (e / np.sqrt((l1 ** 2).sum(1) + (l2 ** 2).sum(1)))[:, None]

    def jacobian(self, T):
        R, t = T[:3, :3], T[:3, 3]
        e, l1, l2 = self._lines(hat(t) @ R)
        g = (l1 ** 2).sum(1) + (l2 ** 2).sum(1)
        s, w = 1 / np.sqrt(g)[:, None], (e / g ** 1.5)[:, None]
        a = self.h2 * s
        a[:, :2] -= w * l2                                                                  # d r / d F = h1 a^T - w (l1, 0) h2^T
        dF = self.h1[:, :, None] * a[:, None]
        dF[:, :2] -= (w * l1)[:, :, None] * self.h2[:, None]
        dE = np.array([hat(t) @ R @ hat(k) for k in np.eye(3)] + [hat(k) @ R for k in self._across(t)])
        return dF.reshape(-1, 9) @ (self.K1.T @ dE @ self.K1).reshape(5, 9).T

    @staticmethod
    def _across(t):
        return np.linalg.svd(t[None])[2][1:]

    def retract(self, T, d):
        from ..core.lie_single import exp_so3
        t = T[:3, 3] + d[3:] @ self._across(T[:3, 3])
        return make_T(T[:3, :3] @ exp_so3(d[:3]), t / np.linalg.norm(t))


def refine_essential(T12, x1, x2, K, kernel=L2, iters=20):
    """T_12 with |t| = 1 that minimises the kernel's cost of the matches' Sampson distances (pixels), from T12, by Levenberg-Marquardt. Unlike a
    refit by eight points it stays among the essential matrices, and it works on a plane."""
    return solve(RelativeProblem(x1, x2, K), T12, kernel=kernel, max_iter=iters, dx_tol=1e-7)[0]


def _epipolar_inliers(F, h1, h2, thr):
    """For models F (M, 3, 3) in pixels the mask (M, N) of twoview.ransac_essential: both epipolar distances at most thr. NaN is no inlier."""
    l1, l2 = F @ h2.T, F.swapaxes(1, 2) @ h1.T
    e = (h1.T * l1).sum(1)
    return e * e <= thr * thr * np.minimum(l1[:, 0] ** 2 + l1[:, 1] ** 2, l2[:, 0] ** 2 + l2[:, 1] ** 2)


def _in_front(R, t, r1, r2, eps):
    """Which matches lie in front of both cameras, from their rays r1, r2 (N, 3) with z = 1: one mask for the pose (R, t) and one for (R, -t).
    The depths solve z1 r1 - z2 R r2 = t in least squares, up to a positive factor. A match whose rays, once turned into one frame, meet the
    image plane within eps of each other is as good as at infinity: the sign of its depth is noise, and it counts as in front."""
    q = r2 @ R.T
    c = np.cross(r1, q)
    z1, z2 = (c * np.cross(t, q)).sum(1), (c * np.cross(t, r1)).sum(1)
    d = r1[:, :2] * q[:, 2:] - q[:, :2]
    far = (q[:, 2] > 0) & ((d ** 2).sum(1) <= (eps * q[:, 2]) ** 2)
    return ((z1 > 0) & (z2 > 0)) | far, ((z1 < 0) & (z2 < 0)) | far


def _other_pose(T, r1, r2, eps):
    """If the matches are of a plane, the second pose that explains it as well as T does, with |t| = 1, otherwise None. With R and t known,
    r1 ~ (R + t n^T) r2 is linear in n. It counts as a plane when that homography sends half of the matches to within eps."""
    R, t = T[:3, :3], T[:3, 3]
    q, c = r2 @ R.T, np.cross(t, r1)                                                         # r1 x (q + t (n . r2)) = 0
    A = np.einsum("n,ni,nj->ij", (c ** 2).sum(1), r2, r2)
    if not np.linalg.cond(A) < 1e12:
        return None
    H = R + np.outer(t, np.linalg.solve(A, ((np.cross(r1, q) * c).sum(1)) @ r2))
    p = r2 @ H.T
    if (((p[:, :2] - r1[:, :2] * p[:, 2:]) ** 2).sum(1) <= (eps * p[:, 2]) ** 2).mean() < 0.5:
        return None
    turn = lambda P: np.trace(P[0].T @ R)
    Ro, to, _ = min(tv.decompose_homography(H), key=turn)
    return make_T(Ro, to / np.linalg.norm(to)) if to.any() else None


def ransac_five_point(x1, x2, K, thr=1.0, p=0.999, max_iter=2000, rng=None):
    """E from matches in normalised coordinates (N, 2), some of them wrong: five_point inside RANSAC, then refine_essential with a Cauchy
    kernel at thr on the matches within 3 thr, so that the pose hardly depends on the samples drawn. A drop-in for
    twoview.ransac_essential: the same arguments in the same units, and the same returns E, inlier mask, samples drawn;
    twoview.relative_pose turns E and the inliers into T_12.

    An inlier has both epipolar distances within thr pixels and lies in front of both cameras. A match whose rays differ by less than thr
    pixels once the rotation is removed is as good as at infinity, where the sign of its depth is noise, and counts as in front.

    ValueError means no answer: fewer than six matches, or a consensus that unrelated matches would also reach (false_alarms, on distinct
    keypoints, one expected in 1000 image pairs). An answer is not always a full one, and then a RuntimeWarning says which:
    no translation shows (the rotation that fits the inliers' rays best leaves a median twoview.derotated_parallax under thr):
    t is arbitrary, and R is what a fit against an arbitrary t gives;
    two poses of a plane keep the same number of inliers at 3 thr, as where all its points are nearer to one camera, and one of them
    comes back: twoview.ransac_homography and decompose_homography give both. Where a point or two tell the two apart, noise can still
    pick the wrong one without a warning."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    n, rng = len(x1), np.random.default_rng(0) if rng is None else rng
    if n < 6:
        raise ValueError(f"{n} matches: five give a pose, and at least one more has to confirm it")
    Ki = np.linalg.inv(K)
    h1, h2 = _h(x1) @ K.T, _h(x2) @ K.T

    def essential(T):
        return hat(T[:3, 3]) @ T[:3, :3]

    def inliers(E, thr=thr):
        return _epipolar_inliers(Ki.T @ E @ Ki, h1, h2, thr)

    def seen(E, thr=thr):
        """T_12 of one E and its inliers in front of both cameras: of its four poses, the one with most of them."""
        m = inliers(E[None], thr)[0]
        four, i = tv.decompose_essential(E), np.flatnonzero(m)
        front = [f for R, t in four[::2] for f in _in_front(R, t, r1[i], r2[i], thr / K[0, 0])]      # in the order of the four: t, then -t
        j = int(np.argmax([f.sum() for f in front]))
        m[i] = front[j]
        return make_T(*four[j]), m

    r1, r2 = _h(x1), _h(x2)
    T, best, k = _ransac(n, 5, lambda i: five_point(x1[i], x2[i])[0], lambda E: inliers(E).sum(1), seen, p, max_iter, rng)
    def finish(T):
        for iters in ROUNDS:
            near = seen(essential(T), 3 * thr)[1]
            T, m = seen(essential(refine_essential(T, x1[near], x2[near], K, cauchy(thr), iters)))
        return T, m
    tie = False
    if best.any():
        T, best = finish(T)
        other = _other_pose(T, r1[best], r2[best], 3 * thr / K[0, 0])
        if other is not None:                                                              # a plane: chance decided which of its two poses won
            other, m = finish(other)
            a, b = (seen(essential(P), 3 * thr)[1].sum() for P in (T, other))                # thr cuts right matches off at random, 3 thr does not
            apart = np.arccos(np.clip((np.trace(T[:3, :3].T @ other[:3, :3]) - 1) / 2, -1, 1))
            tie = a == b and apart > 3 * thr / K[0, 0]                                       # closer, and it is one pose reached twice
            if (b, m.sum()) > (a, best.sum()):
                T, best = other, m
    E = essential(T) if best.any() else np.zeros((3, 3))
    F = (Ki.T @ E @ Ki)[None]
    _check(best, _keypoints(h1[:, :2], thr), _keypoints(h2[:, :2], thr), 5, 10, lambda i, j: _epipolar_inliers(F, h1[i], h2[j], thr), k, rng)
    u, v = (r[best] / np.linalg.norm(r[best], axis=1, keepdims=True) for r in (r1, r2))
    U, _, Vt = np.linalg.svd(u.T @ v)                                  # the rotation alone that fits the rays best (Kabsch); R is not asked, because
    alone = U * [1, 1, np.linalg.det(U @ Vt)] @ Vt                     # against an arbitrary t it takes up noise
    if np.median(tv.derotated_parallax(alone, x1[best], x2[best], K)) < thr:
        warnings.warn("no translation shows in these matches, a rotation alone explains them: the direction of t is arbitrary", RuntimeWarning, stacklevel=2)
    elif tie:
        warnings.warn("two poses of a plane keep the same matches and this is one of them: twoview.ransac_homography and decompose_homography "
                      "give both", RuntimeWarning, stacklevel=2)
    return E / np.linalg.norm(E), best, k


def ransac_p3p(X, u, K, thr=2.0, p=0.999, max_iter=2000, rng=None):
    """T_CW from world points X (N, 3) and the pixels u (N, 2) where a pinhole K sees them, some of the pairs wrong: p3p inside RANSAC, then
    least squares with a Cauchy kernel at thr on the pairs within 3 thr. Returns T_CW, inlier mask, samples drawn.

    An inlier lies in front of the camera and projects within thr pixels. ValueError means no answer: fewer than four pairs, or a consensus
    that unrelated pairs would also reach (false_alarms, on distinct points). Points of one plane are no problem. Points of one line give no pose,
    and neither do points so far away, compared with their spread, that thr pixels hide the translation: the pose then comes back with a large
    error, which the inverse of J^T J of twoview.PnPProblem shows."""
    X, u = np.asarray(X, float), np.asarray(u, float)
    n, rng = len(X), np.random.default_rng(0) if rng is None else rng
    if n < 4:
        raise ValueError(f"{n} points: three give up to four poses, and at least one more has to choose")
    x = _h(u) @ np.linalg.inv(K).T

    def inliers(T, X=X, u=u, thr=thr):
        Y = K @ (T[:, :3, :3] @ X.T + T[:, :3, 3:])
        d = Y[:, :2] - u.T * Y[:, 2:]
        return ((d ** 2).sum(1) <= thr * thr * Y[:, 2] ** 2) & (Y[:, 2] > 0)
    T, best, k = _ransac(n, 3, lambda i: p3p(x[i, :2], X[i])[0], lambda T: inliers(T).sum(1), lambda T: (T, inliers(T[None])[0]), p, max_iter, rng)
    for iters in ROUNDS if best.any() else ():
        near = inliers(T[None], thr=3 * thr)[0]
        T = solve(vo.PnP(X[near], u[near], K), T, kernel=cauchy(thr), max_iter=iters, dx_tol=1e-9)[0]
        best = inliers(T[None])[0]

    _check(best, np.unique(X, axis=0, return_inverse=True)[1].ravel(), _keypoints(u, thr), 3, 4, lambda i, j: inliers(T[None], X[i], u[j]), k, rng)
    return T, best, k
