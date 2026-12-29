"""The sliding window of slamfoundry.vio: Window, its arrays for the compiled kernel, and run_window. A part of slamfoundry.vio."""
import copy
import os
from functools import partial

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from ..core.lie_single import hat
from ..core.pose import inv_T
from .. import _native
from ..optim.opt import SolveReport, _factor_of, extent
from ..sensors import preint as pre
from ._vio_sim import Noise, State, project
from ._vio_imu import (_Pim, _exp, _imu_jac, _imu_jac_exact, _log, _whiten, check_input, imu_between, imu_residual)

BEHIND = 1e3        # whitened error charged for a point less than 0.1 m in front of the camera; the same in window.cpp


# ---------------------------------------------------------------- sliding window (eq-window-cost)


def _kernel():
    """The compiled window (slamfoundry/_native/window.cpp) when SLAMFOUNDRY_WINDOW_KERNEL=1 asks for it and it is there, else None. It is experimental: it
    failed its rule on EuRoC, so the window runs in NumPy (docs/native-kernels.md, "The window kernel")."""
    return _native.load("window") if os.environ.get("SLAMFOUNDRY_WINDOW_KERNEL") == "1" else None


def _inv3(H):
    """Inverse of the landmarks' 3x3 blocks with a small ridge relative to each block's trace: a lone mono point is
    rank 2, and one close to the camera has entries near 1e8, where an absolute ridge is lost (ledger.md, M1)."""
    return np.linalg.inv(H + (1e-9 + 1e-9 * np.trace(H, axis1=1, axis2=2))[:, None, None] * np.eye(3))


def _pinv3(H):
    """The same without the ridge: a lone mono point (rank 2) takes the pseudo-inverse. NaN stays NaN, as in _inv3, so optimize says
    "not finite" and not that eigenvalues did not converge."""
    return np.linalg.pinv(H, 1e-12, hermitian=True) if np.isfinite(H).all() else np.full_like(H, np.nan)


def _ginv(H):
    """A generalised inverse of a keyframe's block (rows of three per unit). A keyframe that shares a single landmark with the others is tied in three of
    its six directions only; the rest is rounding, and dividing by it put -0.9 of information into the prior: a stereo-only run left MH_03 by 5.5 m.
    With every unit scaled to 1 that rounding is 1e-11 at most, and what was measured 9e-9 at least (tools/window_flights.py)."""
    s = np.repeat(np.diag(H).reshape(-1, 3).max(1), 3)
    s = 1 / np.sqrt(np.where(s > 0, s, 1.0))
    return np.linalg.pinv(H * np.outer(s, s), 1e-10, hermitian=True) * np.outer(s, s)


def _anchored(H, g, xl, anchor):
    """The prior of a stereo-only window with its gauge put back. No image measures a rigid motion of the whole window, so what (H, g) says along the six
    of them (at the states xl) is only what is left of the start's prior, down to nothing when no marginalised landmark ties the keyframe that left to the
    rest. It is projected out, which changes nothing between the keyframes, and the oldest keyframe gets anchor, the (6, 6) information of the start over
    (phi, p), in its place (a gauge prior, Zhang, Gallego and Scaramuzza 2018)."""
    G = np.zeros((len(g), 6))                                     # columns: translation, then rotation about the world's origin
    for i, x in enumerate(xl):
        G[15 * i:15 * i + 3, 3:] = x.R.T
        G[15 * i + 3:15 * i + 6] = np.hstack([np.eye(3), -hat(x.p)])
    Q = np.linalg.qr(G)[0]
    H = H - Q @ (Q.T @ H)
    H = H - (H @ Q) @ Q.T
    H[:6, :6] += anchor
    return 0.5 * (H + H.T), g - Q @ (Q.T @ g)


def _factor(w, kernel):
    """SolveReport.weakest's factorisation of window w: the reduced normal matrix at w, without damping, by the kernel where there is
    one. The factor of optimize's last step is another matrix: it damps the landmarks before they are eliminated."""
    return _factor_of(w._information() if kernel is None else _Flat(w, kernel)._reduced()[0])


def _layout(X, L):
    """SolveReport.weakest's variables, (keyframe, part), and sizes: the scene and the path for p, 1 rad for phi, none for v and the biases."""
    one = np.r_[np.ones(3), np.full(3, extent(np.array([x.p for x in X] + list(L.values())))), np.full(9, np.inf)]
    names = [(k, part) for k in range(len(X)) for part in ("phi", "p", "v", "b_g", "b_a")]
    return names, np.repeat(np.arange(len(names)), 3), np.tile(one, len(X))


def _minus(X, X0):
    """States X minus the states X0 at the start of the same list, 15 numbers each."""
    return np.concatenate([np.r_[_log(b.R.T @ a.R), a.p - b.p, a.v - b.v, a.bg - b.bg, a.ba - b.ba] for a, b in zip(X, X0)])


class Window:
    """Fixed-lag smoother over the last n_win keyframes (eq-window-cost): preintegrated IMU factors and bias random
    walks between consecutive keyframes, stereo reprojection factors with a Huber kernel to world landmarks, and a
    Gaussian prior left by marginalisation. Landmarks are eliminated with the Schur complement in every solve; when
    the window is full, the oldest keyframe and the landmarks it sees are marginalised into the prior (eq-schur-marg).
    imu=False gives a stereo-only window (visual odometry) on the same code. Only the images tie its keyframes to each
    other, so it marginalises only the landmarks that the newest keyframe no longer sees, and drops what the oldest keyframe
    saw of the others, which stay (see marginalize). Its global pose is a choice, not a measurement: the start's prior on
    (phi, p) is held on whichever keyframe is the oldest, and covariance() is relative to that, not to the start.

    fej: a keyframe that the prior touches keeps the point where its Jacobians are taken, the state it had when it entered
    the prior (first estimates), and landmarks are eliminated without a ridge. Without it every
    marginalisation is linearised elsewhere, and the prior gains information along global position and yaw that no
    measurement gives: 211 to 529 times that of a wide start in 20 s of simulated flight, against 1.0003 at most
    with it (tests/test_first_estimates.py). optimize must use the first estimates too: when it settled where the
    gradient of the present Jacobians is zero, the prior, which has that of the first ones, pushed the window away at every
    marginalisation, and stereo only went from 158 to 218 mm on V2_01 and from 206 to 395 mm on V2_02.
    None, the default, is on with an IMU and off without one, where six runs on each of five flights do not show which is
    better (tools/window_flights.py). fej=False is the window as it was before 28 December 2026.

    report is the SolveReport of the last optimize: it runs iters iterations without a stopping test, so stop is "max_iter" on a
    good day and converged is None; "damping" or "singular" when eight dampings of one iteration gave nothing."""

    def __init__(self, cam, noise=Noise(), n_win=10, imu=True, huber=1.5, iters=4, min_disp=3.0, fej=None):
        self.cam, self.noise, self.n_win, self.imu, self.k, self.iters = cam, noise, n_win, imu, huber, iters
        self.fej = bool(imu) if fej is None else fej
        self.min_disp = min_disp                                  # px; 3 px is 17 m at EuRoC's f b
        self.n_singular = 0
        self.report = None
        self.X, self.t, self.pims, self.obs = [], [], [], []      # obs[k]: (landmark keys, z)
        self.L, self.key, self.next_key = {}, {}, 0               # landmark key -> X; track id -> current key
        self.prior = None                                         # (H, g, xlin list) over all window keyframes
        self.anchor = None                                        # set_prior's information on (phi, p), for imu=False
        self.out = []                                             # (t, State) as each keyframe leaves the window

    # -- bookkeeping
    def add(self, t, ids, z, pim=None, x_guess=None):
        """Add a keyframe at time t with tracks ids (m,) observed at z (m, 3); pim is the preintegration from the
        previous keyframe (None for the first or with imu=False). x_guess: initial state (default: IMU prediction,
        or the previous pose)."""
        if x_guess is None:
            xp = self.X[-1]
            if self.imu and pim is not None:
                R, v, p = pre.predict(xp.R, xp.v, xp.p, pim, xp.bg, xp.ba)
                x_guess = State(R, p, v, xp.bg, xp.ba)
            else:
                x_guess = self._pnp(ids, z) or xp
        keys = np.empty(len(ids), int)
        for n_, tr in enumerate(ids):
            if tr not in self.key:
                self.key[tr] = self.next_key
                self.next_key += 1
            keys[n_] = self.key[tr]
        for kk, zz in zip(keys, z):                                 # stereo initialisation of new landmarks
            if kk in self.L or not np.isfinite(zz[2]) or zz[0] - zz[2] < self.min_disp:
                continue
            self.L[kk] = self._backproject(x_guess, zz)
        self.X.append(x_guess); self.t.append(t); self.pims.append(pim); self.obs.append((keys, np.asarray(z, float)))
        if len(self.X) > 1:
            self.optimize()
        if len(self.X) > self.n_win:
            self.marginalize()

    def _pnp(self, ids, z):
        """Body pose from the landmarks already in the window seen by this keyframe: P3P in RANSAC (slamfoundry.vo)."""
        from ..frontend.vo import pnp_ransac
        m = [(self.L[self.key[tr]], zz[:2]) for tr, zz in zip(ids, z) if tr in self.key and self.key[tr] in self.L]
        if len(m) < 10:
            return None
        T_cw, inl = pnp_ransac(np.array([a for a, _ in m]), np.array([u for _, u in m]), self.cam.K)
        if T_cw is None or inl.sum() < 10:
            return None
        T = inv_T(T_cw) @ inv_T(self.cam.T_BC)
        xp = self.X[-1]
        return State(T[:3, :3], T[:3, 3], xp.v, xp.bg, xp.ba)

    def _backproject(self, x, z):
        K, b = self.cam.K, self.cam.b
        d = z[0] - z[2]
        Z = K[0, 0] * b / d
        Xc = np.array([(z[0] - K[0, 2]) / K[0, 0] * Z, (z[1] - K[1, 2]) / K[1, 1] * Z, Z])
        Xb = self.cam.T_BC[:3, :3] @ Xc + self.cam.T_BC[:3, 3]
        return x.R @ Xb + x.p

    def set_prior(self, sig):
        """Prior on the first keyframe: sig = 15 standard deviations (phi, p, v, b_g, b_a). Fixes the gauge."""
        self.prior = (np.diag(1.0 / np.asarray(sig, float) ** 2), np.zeros(15), [self.X[0]])
        self.anchor = self.prior[0][:6, :6].copy()

    # -- linear system
    def _first(self):
        """Where the Jacobians of each keyframe are taken with fej: a state of the prior stays at its first estimate."""
        xl = self.prior[2] if self.prior is not None else []
        return [*xl, *self.X[len(xl):]]

    def _visual(self, kfs, keys_all, at=None):
        """Rows of every reprojection factor of keyframes kfs on landmarks keys_all: whitened residuals (m, 3) with
        the mono rows only where u_R is missing, Jacobians wrt (phi, p) of the keyframe (m, 3, 6) and wrt the
        landmark (m, 3, 3), keyframe index and landmark column. at: the states where the Jacobians are taken, if not
        at the estimate."""
        kidx, lidx, rs, Jc, Jl = [], [], [], [], []
        col = {kk: c for c, kk in enumerate(keys_all)}
        RCB = self.cam.T_BC[:3, :3].T
        for ki in kfs:
            keys, z = self.obs[ki]
            m = np.array([kk in col for kk in keys], bool)
            if not m.any():
                continue
            x = self.X[ki]
            Xw = np.array([self.L[kk] for kk in keys[m]])
            zh, Xc, Jz = project(self.cam, x.R, x.p, Xw)
            behind = Xc[:, 2] < 0.1                                   # a point behind the camera pulls on nothing,
            pulls = ~behind
            if at is not None:
                x = at[ki]
                _, Xf, Jz = project(self.cam, x.R, x.p, Xw)
                pulls &= ~(Xf[:, 2] < 0.1)
            y = (Xw - x.p) @ x.R                                     # R^T (X - p)
            dphi = RCB @ hat(y)                                       # d Xc / d phi
            dp = -RCB @ x.R.T
            r = (zh - z[m]) / self.cam.sigma
            mono = ~np.isfinite(z[m, 2])
            r[mono, 2] = 0
            r[behind] = BEHIND, 0, 0                                  # but costs what _cost charges for it
            J1 = np.concatenate([Jz @ dphi, np.broadcast_to(Jz @ dp, (len(y), 3, 3))], 2) / self.cam.sigma
            J2 = Jz @ (RCB @ x.R.T) / self.cam.sigma
            J1[mono, 2] = 0; J2[mono, 2] = 0
            J1[~pulls] = 0; J2[~pulls] = 0
            rs.append(r); Jc.append(J1); Jl.append(J2)
            kidx.append(np.full(m.sum(), ki)); lidx.append([col[kk] for kk in keys[m]])
        if not rs:
            return None
        return np.concatenate(rs), np.concatenate(Jc), np.concatenate(Jl), np.concatenate(kidx), np.concatenate(lidx)

    def _imu_terms(self, i, at=None):
        """Whitened IMU residual and bias-walk residual between keyframes i and i+1 with Jacobians (15 + 6 rows, 30
        columns: state i then state i+1), taken at the states at, if not at the estimate."""
        pim, xi, xj = self.pims[i + 1], self.X[i], self.X[i + 1]
        r9, J24 = _imu_jac(xi, xj, pim) if at is None else (_imu_jac_exact(xi, xj, pim)[0], _imu_jac_exact(at[i], at[i + 1], pim)[1])
        W = self._W(i + 1)
        J = np.zeros((15, 30))
        J[:9, :15], J[:9, 15:24] = W @ J24[:, :15], W @ J24[:, 15:24]
        sb = np.r_[np.full(3, self.noise.bg), np.full(3, self.noise.ba)] * np.sqrt(pim.dt)
        rb = (np.r_[xj.bg - xi.bg, xj.ba - xi.ba]) / sb
        J[9:, 9:15], J[9:, 24:30] = -np.diag(1 / sb), np.diag(1 / sb)
        return np.r_[W @ r9, rb], J

    def _W(self, i):
        """Whitening matrix of the IMU factor ending at keyframe i, computed once per factor."""
        pim = self.pims[i]
        if not hasattr(pim, "W"):
            self.pims[i] = pim = _Pim(*pim, W=_whiten(pim.cov))
        return pim.W

    def _prior_terms(self):
        H, g, xl = self.prior
        d = _minus(self.X, xl)
        return g + H @ d, H, 0.5 * d @ H @ d + g @ d             # gradient, Hessian, cost (to a constant)

    def _system(self, kfs=None, keys=None, imu=None, prior=True, freeze=True, at=None):
        """Normal equations of the current window: (Hcc, gc) over 15 per keyframe, the landmark blocks and the cost.
        kfs, keys restrict the visual factors; imu and prior switch those factors off (for marginalisation).
        at: as in _visual."""
        n = len(self.X)
        imu = self.imu if imu is None else imu
        kfs = range(n) if kfs is None else kfs
        keys = list(self.L) if keys is None else keys
        Hcc, gc = np.zeros((15 * n, 15 * n)), np.zeros(15 * n)
        Hll, gl, Hcl = np.zeros((len(keys), 3, 3)), np.zeros((len(keys), 3)), np.zeros((15 * n, 3 * len(keys)))
        cost = 0.0
        vis = self._visual(kfs, keys, at)
        if vis is not None:
            r, Jc, Jl, ki, li = vis
            e = np.linalg.norm(r, axis=1)
            w = np.where(e <= self.k, 1.0, self.k / np.maximum(e, 1e-12))   # Huber weights (IRLS)
            cost += np.where(e <= self.k, 0.5 * e**2, self.k * e - 0.5 * self.k**2).sum()
            Hc = np.einsum("n,nri,nrj->nij", w, Jc, Jc)
            Hx = np.einsum("n,nri,nrj->nij", w, Jc, Jl)
            for a in range(6):
                np.add.at(gc, 15 * ki + a, w * np.einsum("nr,nr->n", Jc[:, :, a], r))
                for b_ in range(6):
                    np.add.at(Hcc, (15 * ki + a, 15 * ki + b_), Hc[:, a, b_])
                for b_ in range(3):
                    np.add.at(Hcl, (15 * ki + a, 3 * li + b_), Hx[:, a, b_])
            np.add.at(Hll, li, np.einsum("n,nri,nrj->nij", w, Jl, Jl))
            np.add.at(gl, li, np.einsum("n,nri,nr->ni", w, Jl, r))
        if imu:
            for i in range(n - 1):
                if self.pims[i + 1] is None:
                    continue
                r, J = self._imu_terms(i, at)
                s = slice(15 * i, 15 * i + 30)
                Hcc[s, s] += J.T @ J; gc[s] += J.T @ r; cost += 0.5 * r @ r
        if prior and self.prior is not None:
            g, H, c = self._prior_terms()
            m = len(g)
            Hcc[:m, :m] += H; gc[:m] += g; cost += c
        if freeze and not self.imu:                                # ponytail: freeze v and biases without an IMU
            for i in range(n):
                Hcc[15 * i + 6:15 * i + 15, 15 * i + 6:15 * i + 15] += 1e9 * np.eye(9)
        return Hcc, gc, Hll, gl, Hcl, cost, keys

    def _retract(self, dx, keys, dl):
        X = [State(x.R @ _exp(dx[15 * i:15 * i + 3]), x.p + dx[15 * i + 3:15 * i + 6], x.v + dx[15 * i + 6:15 * i + 9],
                   x.bg + dx[15 * i + 9:15 * i + 12], x.ba + dx[15 * i + 12:15 * i + 15]) for i, x in enumerate(self.X)]
        L = {kk: self.L[kk] + dl[c] for c, kk in enumerate(keys)}
        return X, L

    def _cost(self):
        """The cost of eq-window-cost at the current estimate, without Jacobians."""
        c = 0.0
        for (keys, z), x in zip(self.obs, self.X):
            m = np.array([kk in self.L for kk in keys], bool)
            if not m.any():
                continue
            zh, Xc, _ = project(self.cam, x.R, x.p, np.array([self.L[kk] for kk in keys[m]]))
            r = (zh - z[m]) / self.cam.sigma
            r[~np.isfinite(z[m, 2]), 2] = 0
            e = np.linalg.norm(r, axis=1)
            e[Xc[:, 2] < 0.1] = BEHIND                             # a step that puts a point behind is refused
            c += np.where(e <= self.k, 0.5 * e**2, self.k * e - 0.5 * self.k**2).sum()
        if self.imu:
            for i in range(len(self.X) - 1):
                pim, xi, xj = self.pims[i + 1], self.X[i], self.X[i + 1]
                if pim is None:
                    continue
                r = self._W(i + 1) @ imu_residual(xi.R, xi.v, xi.p, xj.R, xj.v, xj.p, pim, xi.bg, xi.ba)
                sb = np.r_[np.full(3, self.noise.bg), np.full(3, self.noise.ba)] * np.sqrt(pim.dt)
                rb = np.r_[xj.bg - xi.bg, xj.ba - xi.ba] / sb
                c += 0.5 * (r @ r + rb @ rb)
        if self.prior is not None:
            c += self._prior_terms()[2]
        return c

    def _reduced(self, lam=0.0):
        """The normal equations of the window with the landmarks eliminated by the Schur complement (eq-ba-schur): S, b,
        the cost, and what _moved needs to find the landmarks' step. lam damps the landmarks' blocks before that."""
        Hcc, gc, Hll, gl, Hcl, cost, keys = self._system(at=self._first() if self.fej else None)
        Hll_i = (_pinv3 if self.fej else _inv3)(Hll * (1 + lam * np.eye(3)))
        HclD = np.einsum("cli,lij->clj", Hcl.reshape(len(gc), -1, 3), Hll_i).reshape(len(gc), -1)
        return Hcc - HclD @ Hcl.T, gc - HclD @ gl.ravel(), cost, (keys, Hll_i, gl, Hcl)

    def _moved(self, dx, el):
        """The states and landmarks after the step dx of the states and the landmarks' own step, solved back from it."""
        keys, Hll_i, gl, Hcl = el
        return self._retract(dx, keys, -np.einsum("lij,lj->li", Hll_i, gl + (Hcl.T @ dx).reshape(-1, 3)))

    def optimize(self):
        """Levenberg-Marquardt on the window with the landmarks eliminated by the Schur complement (eq-ba-schur). The
        damping goes on the landmarks too: with it on the states alone, one landmark whose full step overshoots makes
        every try fail, and the whole window stays where it is (tools/window_fej.py)."""
        kernel = _kernel()
        w = self if kernel is None else _Flat(self, kernel)
        lam = 1e-4
        self.report = rep = SolveReport(converged=None)
        for _ in range(self.iters):
            unsolved = 0
            for _try in range(8):
                S, b, cost, el = w._reduced(lam)
                A = S + lam * np.diag(np.diag(S)) + 1e-9 * np.eye(len(S))
                if not rep.cost:
                    rep.cost.append(float(cost))
                try:
                    dx = -cho_solve(cho_factor(A), b)
                except np.linalg.LinAlgError:                      # an unconstrained direction: damp more
                    self.n_singular += 1
                    unsolved += 1
                    lam *= 10
                    continue
                except ValueError as err:                          # SciPy refuses NaN and inf
                    rep.stop, rep.finite = "not finite", False
                    raise ValueError("Window.optimize: the normal equations are not finite; look at the observations and the IMU") from err
                X0, L0 = w.X, w.L
                w.X, w.L = w._moved(dx, el)
                new = w._cost()
                if new < cost:
                    lam = max(lam / 10, 1e-8)
                    rep.accepted += 1
                    rep.cost.append(float(new))
                    rep.mu.append(lam)
                    break
                w.X, w.L = X0, L0
                lam *= 10
                rep.rejected += 1
            else:
                rep.stop, rep.singular = ("singular", True) if unsolved == 8 else ("damping", False)
                break
        if w is not self:
            self.X, self.L = w.states()
        now = copy.copy(self)                                      # the window as it is here: add and marginalize change these
        now.X, now.t, now.pims, now.obs, now.L = list(self.X), list(self.t), list(self.pims), list(self.obs), dict(self.L)
        now.report = None                                          # or the report and its window hold each other
        rep.normal_at(now._information)
        rep.factor_at(partial(_factor, now, kernel), partial(_layout, now.X, now.L))

    def marginalize(self):
        """Marginalise the oldest keyframe and the landmarks it sees (eq-schur-marg): build the normal equations of
        every factor touching them at the current estimate (the old prior, the first IMU and bias factors, all
        observations of those landmarks), eliminate them with the Schur complement, and keep the result as the new
        prior over the remaining keyframes, linearised here (with fej: at their first estimates). Every observation of those landmarks is now inside the
        prior, so they leave the window with all their observations: keeping a continuing track's observations as
        factors would count them twice, once in the prior and once as factors, and make the window over-confident
        (tests/test_vio.py). A track that continues starts a new landmark from the next keyframe that sees it.

        With imu=False that cuts the window in two: the next keyframes share no landmark with the older ones, and the prior's hold on
        them goes with the last old one (on V2_01 at rest, information on the global pose from 2e3 to 8e-9 at keyframe 20, the same in
        60-digit arithmetic). So only the landmarks the newest keyframe no longer sees are marginalised; what the oldest keyframe saw of
        the others is dropped, and they stay in the window (Leutenegger et al. 2015, partial marginalisation). Then _anchored."""
        n = len(self.X)
        keys0 = [kk for kk in self.obs[0][0] if kk in self.L]
        if not self.imu:
            newest = set(self.obs[-1][0].tolist())
            keys0 = [kk for kk in keys0 if kk not in newest]
        at = self._first() if self.fej else None
        kernel = _kernel()
        Hcc = np.zeros((15 * n, 15 * n)); gc = np.zeros(15 * n)
        if kernel is not None:
            Hcc, gc, *_ = kernel.reduce(*_Flat(self, kernel, keys0, 1).args(), x_jac=None if at is None else _pack(at))
        elif keys0:
            Hcc, gc, Hll, gl, Hcl, _, _ = self._system(range(n), keys0, imu=False, prior=False, freeze=False, at=at)
            Hll_i = (_pinv3 if self.fej else _inv3)(Hll)             # the ridge would add information too, 1.2 times in 10 s
            HclD = np.einsum("cli,lij->clj", Hcl.reshape(15 * n, -1, 3), Hll_i).reshape(15 * n, -1)
            Hcc, gc = Hcc - HclD @ Hcl.T, gc - HclD @ gl.ravel()
        if kernel is None and self.imu and self.pims[1] is not None:
            r, J = self._imu_terms(0, at)
            Hcc[:30, :30] += J.T @ J; gc[:30] += J.T @ r
        if self.prior is not None:
            g, H, _ = self._prior_terms()
            m = len(g)
            Hcc[:m, :m] += H; gc[:m] += g
        if not self.imu:                                           # v and biases carry no information here
            for i in range(n):
                Hcc[15 * i + 6:15 * i + 15, 15 * i + 6:15 * i + 15] += 1e-6 * np.eye(9)
        Hmm, Hmr, Hrr = Hcc[:15, :15], Hcc[:15, 15:], Hcc[15:, 15:]
        Hmm_i = _ginv(Hmm) if self.fej else np.linalg.inv(Hmm + 1e-12 * np.eye(15))
        Hp = Hrr - Hmr.T @ Hmm_i @ Hmr
        gp = gc[15:] - Hmr.T @ Hmm_i @ gc[:15]
        self.prior = (0.5 * (Hp + Hp.T), gp, list(self.X[1:]))
        if at is not None:                                         # that gradient is at the estimate: moved to the first estimates
            H, g, X = self.prior
            self.prior = (H, g - H @ _minus(X, at[1:]), at[1:])
        if not self.imu and self.anchor is not None:
            self.prior = (*_anchored(*self.prior, self.anchor), self.prior[2])
        self.out.append((self.t[0], self.X[0]))
        self.X, self.t, self.pims, self.obs = self.X[1:], self.t[1:], self.pims[1:], self.obs[1:]
        self.pims[0] = None
        for kk in keys0:                                           # all their observations are in the prior now
            self.L.pop(kk)
        live = set(np.concatenate([k_ for k_, _ in self.obs])) if self.obs else set()
        for kk in [kk for kk in self.L if kk not in live]:          # landmarks no keyframe sees any more
            self.L.pop(kk)
        self.key = {tr: kk for tr, kk in self.key.items() if kk in self.L}

    def _information(self):
        """The normal matrix of the window's states with the landmarks eliminated, without damping."""
        Hcc, _, Hll, _, Hcl, _, _ = self._system(at=self._first() if self.fej else None)
        B = Hcl.reshape(len(Hcc), -1, 3)                            # exact: _inv3's ridge would show in the 6th digit
        return Hcc - np.einsum("cli,dli->cd", np.einsum("cli,lij->clj", B, _pinv3(Hll)), B)

    def covariance(self, k=-1):
        """Covariance (15, 15) of the error of keyframe k of the window, by default the newest, given everything the window
        has seen: the inverse of the reduced normal equations. Order (phi, p, v, b_g, b_a), with R_true = R Exp(phi) and the
        rest true minus estimate. The Huber weights count as they stand (tools/window_nees.py says what that does). With
        imu=False only phi and p mean anything."""
        H = self._information()
        k = range(len(self.X))[k]
        return cho_solve(cho_factor(H), np.eye(len(H))[:, 15 * k:15 * k + 15])[15 * k:15 * k + 15]

    def joint_covariance(self):
        """Covariance (30, 30) of the errors of the two newest keyframes, the older first, each as in covariance. It needs two keyframes. With the compiled
        kernel where it is asked for (SLAMFOUNDRY_WINDOW_KERNEL=1): the same to 1e-8 of the deviations on a window of EuRoC V2_01, in 2 ms instead of 30."""
        kernel = _kernel()
        H = self._information() if kernel is None else _Flat(self, kernel)._reduced()[0]
        return cho_solve(cho_factor(H), np.eye(len(H))[:, -30:])[-30:]

    def flush(self):
        """The keyframes still in the window, appended to the output at the end of a run."""
        self.out += list(zip(self.t, self.X))
        return self.out


def _pack(X):
    """States as rows of 21 numbers (R, p, v, b_g, b_a), the layout of slamfoundry/_native/window.cpp."""
    return np.array([np.concatenate([x.R.ravel(), x.p, x.v, x.bg, x.ba]) for x in X])


class _Flat:
    """A Window as flat arrays for the compiled kernel, built once per optimize: X (n, 21) and L (m, 3) are the estimate
    and move; observations, IMU factors and the prior stay. _reduced, _moved and _cost are Window's, on these arrays.
    keys restricts the landmarks and n_imu the IMU factors to the first few (for marginalisation)."""

    def __init__(self, w, kernel, keys=None, n_imu=None):
        self.w, self.kernel, self.keys = w, kernel, list(w.L) if keys is None else keys
        col = {kk: c for c, kk in enumerate(self.keys)}
        lm = [np.array([col.get(kk, -1) for kk in ks.tolist()], int) for ks, _ in w.obs]
        used = np.concatenate(lm) >= 0
        self.X, self.L = _pack(w.X), np.array([w.L[kk] for kk in self.keys]).reshape(-1, 3)
        at = [i for i in range(len(w.X) - 1)[:n_imu] if w.imu and w.pims[i + 1] is not None]
        pims = [(w._W(i + 1), w.pims[i + 1])[1] for i in at]                             # _W attaches the whitening
        pim = np.array([np.concatenate([np.ravel(a) for a in (*q[:11], q.W)]) for q in pims]).reshape(-1, 148)
        self.fixed = (np.repeat(np.arange(len(lm)), [len(a) for a in lm])[used], np.concatenate(lm)[used],
                      np.concatenate([z.reshape(-1, 3) for _, z in w.obs])[used], np.array(at, int), pim,
                      np.repeat([w.noise.bg, w.noise.ba], 3), w.cam.K, w.cam.T_BC, w.cam.b, w.cam.sigma, w.k)
        self.xl = _pack(w.prior[2]) if w.prior is not None else None

    def args(self):
        return self.X, self.L, *self.fixed

    def _prior_terms(self):
        H, g, _ = self.w.prior
        X, xl = self.X[:len(self.xl)], self.xl
        d = X[:, 6:] - xl[:, 6:]                                                         # columns 3 on: p, v, b_g, b_a
        d[:, :3] = _log(np.swapaxes(xl[:, :9].reshape(-1, 3, 3), 1, 2) @ X[:, :9].reshape(-1, 3, 3))
        d = d.ravel()
        Hd = H @ d
        return g + Hd, H, 0.5 * d @ Hd + g @ d

    def _reduced(self, lam=0.0):
        at = None
        if self.w.fej:                                              # as Window._first
            at = self.X if self.xl is None else np.concatenate([self.xl, self.X[len(self.xl):]])
        S, b, cost, l0, Y = self.kernel.reduce(*self.args(), lam, at)
        if self.xl is not None:
            g, H, c = self._prior_terms()
            m = len(g)
            S[:m, :m] += H; b[:m] += g; cost += c
        if not self.w.imu:                                          # as in Window._system
            i = np.arange(len(b)).reshape(-1, 15)[:, 6:].ravel()
            S[i, i] += 1e9
        return S, b, cost, (l0, Y)

    def _moved(self, dx, el):
        l0, Y = el
        d = dx.reshape(-1, 15)
        X = self.X.copy()
        X[:, :9] = (X[:, :9].reshape(-1, 3, 3) @ _exp(d[:, :3])).reshape(-1, 9)
        X[:, 9:] += d[:, 3:]
        return X, self.L - l0 - Y @ d[:, :6].ravel()

    def _cost(self):
        return self.kernel.cost(*self.args()) + (0.0 if self.xl is None else self._prior_terms()[2])

    def states(self):
        return ([State(x[:9].reshape(3, 3), x[9:12], x[12:15], x[15:18], x[18:]) for x in self.X],
                dict(zip(self.keys, self.L)))


def _keyframe(w, kf, imu, x0, sig, dt=None, noise=None):
    """Put keyframe kf = (t, track ids, z) into window w: the first at the state x0 with the prior sig, a later one with imu = (t, gyro, acc), or
    None, preintegrated since the one before with noise, by default the window's. run_window and StereoInertial both do it here."""
    t, ids, z = kf
    if not w.X:
        w.add(t, ids, z, None, x0)
        w.set_prior(sig)
        return
    xb = w.X[-1]
    w.add(t, ids, z, None if imu is None else imu_between(*imu, w.t[-1], t, xb.bg, xb.ba, noise or w.noise, dt))


def run_window(frames, cam, x0, imu=None, noise=Noise(), n_win=10, prior_sig=None, iters=4, log=None, fej=None):
    """Run the window over frames [(t, track ids, z)]; imu = (t, gyro, acc) or None for stereo-only. x0 is the state
    at the first keyframe, fej as in Window. Returns times (K,) and States per keyframe (the estimate when the keyframe left the
    window, a fixed-lag smoother's output)."""
    check_input(frames, cam, imu)
    w = Window(cam, noise, n_win, imu is not None, iters=iters, fej=fej)
    sig = prior_sig if prior_sig is not None else [1e-3] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3
    for n_, kf in enumerate(frames):
        _keyframe(w, kf, imu, x0, sig)
        if log and n_ % 200 == 0:
            log(f"window: keyframe {n_}, {len(w.L)} landmarks")
    out = w.flush()
    return np.array([o[0] for o in out]), [o[1] for o in out]
