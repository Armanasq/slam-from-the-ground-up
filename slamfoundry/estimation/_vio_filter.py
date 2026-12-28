"""The filters of slamfoundry.vio: the MSCKF, the loosely coupled EKF and the observability matrix of their linearisation.
A part of slamfoundry.vio."""
import functools
import warnings
import numpy as np
from scipy.linalg import qr
from scipy.stats import chi2
from ..sensors.imu import strapdown_step
from ..core.lie_single import exp_so3, log_so3, hat, jr_so3
from .. import _native
from ._vio_sim import GW, Noise, State, project
from ._vio_imu import check_input, imu_steps

_chi2_ppf = functools.lru_cache(maxsize=None)(chi2.ppf)       # the gate asks for the same few quantiles all the time
_I3 = np.eye(3)


# ---------------------------------------------------------------- filters: MSCKF and loosely coupled EKF

def triangulate(cam, Rs, ps, z, X0, iters=8):
    """Gauss-Newton for one landmark seen from body poses (Rs, ps) at z (m, 3) (mono rows where u_R is NaN). A step that
    makes the squared pixel error larger is halved until it does not. Without that, a rough depth from one small disparity
    sent up to 4 of 1000 tracks kilometres away or onto the camera (docs/msckf-diagnosis.md)."""
    k = _native.load("msckf")
    if k is not None and len(z):
        return k.triangulate(cam.K, cam.b, cam.T_BC, Rs, ps, z, X0, iters)
    X = np.asarray(X0, float).copy()
    RCB = cam.T_BC[:3, :3].T
    best, c_best, dX, steps = X, np.inf, np.zeros(3), 0
    for _ in range(5 * iters):                                   # evaluations; the bad tracks seen needed at most 17
        H, g, c = np.zeros((3, 3)), np.zeros(3), 0.0
        for R, p, zz in zip(Rs, ps, z):
            zh, _, Jz = project(cam, R, p, X[None])
            J = Jz[0] @ (RCB @ R.T)
            r = zh[0] - zz
            if not np.isfinite(zz[2]):
                J, r = J[:2], r[:2]
            H += J.T @ J; g += J.T @ r; c += r @ r
        if c > c_best * (1 + 1e-9) + 1e-12:                      # the margins are for rounding at the minimum
            dX = 0.5 * dX
            X = best + dX
            continue
        best, c_best = X, c
        if steps == iters:
            return X
        dX = -np.linalg.solve(H + 1e-9 * _I3, g)
        X = X + dX
        steps += 1
        if np.linalg.norm(dX) < 1e-8:
            return X
    return best


def nullspace_project(Hx, Hf, r):
    """Project a feature's stacked residual onto the left null space of Hf (eq-nullspace): Q2^T r and Q2^T Hx, with
    Q2 the last rows - 3 columns of the full QR factor of Hf [@mourikis2007msckf, pdf p. 4, eq. 23]."""
    Q, _ = qr(Hf)                                    # full: Q is (m, m)
    Q2 = Q[:, Hf.shape[1]:]
    return Q2.T @ Hx, Q2.T @ r


class Filter:
    """Error-state EKF over the IMU state (theta, p, v, b_g, b_a) and n_clones body-pose clones (theta, p). With fej,
    the propagation Jacobian uses the first estimates of position and velocity, and every measurement Jacobian of a
    clone uses the clone's first estimate (eq-fej) [@huang2010observability, pdf p. 2; @huang2014towards, pdf p. 4].
    Without it the filter gains information along global position and yaw that no measurement gives: 1028 to 1632
    times that of a wide start in 20 s of simulated flight, against 1.0000 with it (tests/test_first_estimates.py).
    record=True keeps the propagation Jacobians and measurement blocks for the observability matrix."""

    def __init__(self, x0, P0, noise=Noise(), cam=None, n_clones=10, fej=True, record=False, chi2_p=0.95):
        self.R, self.p, self.v, self.bg, self.ba = (np.array(a, float) for a in x0)
        self.P = np.array(P0, float)
        self.noise, self.cam, self.n_clones, self.fej, self.chi2_p = noise, cam, n_clones, fej, chi2_p
        self.p_fe, self.v_fe = self.p.copy(), self.v.copy()          # first estimates of the current IMU state
        self.clones = []                                             # [R, p, R_fe, p_fe, frame, imu step]
        self.tracks = {}                                             # track id -> list of (frame, z)
        self.step, self.record = 0, record
        self.Phi, self.meas = [], []                                 # records for the observability matrix
        self.gate = []                                               # per image: tracks offered to the gate, tracks passed

    def propagate_interval(self, w0, a0, w1, a1, dt):
        """From the stamp of IMU sample (w0, a0) to the next one's (w1, a1), dt later: each sample held over the
        interval centred on its stamp, as slamfoundry.imu.strapdown and slamfoundry.preint hold it. One step of the filter (and
        of the observability records): the interval's Jacobian is the product of the two halves'."""
        F0 = self.propagate(w0, a0, 0.5 * dt)
        F = self.propagate(w1, a1, 0.5 * dt, to_stamp=True) @ F0
        self.step += 1
        if self.record:
            self.Phi.append(F)

    def propagate(self, w_m, a_m, dt, to_stamp=False):
        """One sample held for dt (eq-filter-prop). Mean: the strapdown step, with the specific force rotated by R at
        the start; to_stamp: the sample's stamp is at the end of dt, so the rotation comes first and the specific
        force is rotated by R there. Covariance: P <- Phi P Phi^T + Q. Returns Phi (15 x 15)."""
        k = _native.load("msckf")
        if k is not None:
            q = self.noise
            qd = [q.g**2 * dt] * 3 + [0.25 * q.a**2 * dt**3] * 3 + [q.a**2 * dt] * 3 + [q.bg**2 * dt] * 3 + [q.ba**2 * dt] * 3
            self.R, self.v, self.p, F, top = k.propagate(self.R, self.v, self.p, self.v_fe, self.p_fe, w_m - self.bg,
                                                         a_m - self.ba, GW, qd, self.P, dt, to_stamp, self.fej)
            self.P[:15] = top
            self.P[15:, :15] = top[:, 15:].T
            self.p_fe, self.v_fe = self.p.copy(), self.v.copy()
            return F
        w, a = w_m - self.bg, a_m - self.ba
        Jw = jr_so3(w * dt) * dt
        Rk = self.R @ exp_so3(w * dt) if to_stamp else self.R
        vk, pk = self.v, self.p
        Ra = Rk @ a
        R1, v1, p1 = strapdown_step(Rk, vk, pk, 0 * w if to_stamp else w, a, dt)
        F = np.eye(15)
        F[0:3, 9:12] = -R1 @ Jw
        if self.fej:                                                   # eq-fej
            F[6:9, 0:3] = -hat(v1 - self.v_fe - GW * dt)
            F[3:6, 0:3] = -hat(p1 - self.p_fe - self.v_fe * dt - 0.5 * GW * dt**2)
        else:
            F[6:9, 0:3] = -hat(Ra * dt)
            F[3:6, 0:3] = -hat(0.5 * Ra * dt**2)
        F[3:6, 6:9] = _I3 * dt
        F[3:6, 12:15] = -0.5 * Rk * dt**2
        F[6:9, 12:15] = -Rk * dt
        if to_stamp:                                                   # the gyro bias turned Rk before it rotated a
            F[3:6, 9:12] = 0.5 * hat(Ra) @ Rk @ Jw * dt**2
            F[6:9, 9:12] = hat(Ra) @ Rk @ Jw * dt
        Q = np.diag(np.r_[np.full(3, self.noise.g**2 * dt), np.full(3, 0.25 * self.noise.a**2 * dt**3),
                          np.full(3, self.noise.a**2 * dt), np.full(3, self.noise.bg**2 * dt),
                          np.full(3, self.noise.ba**2 * dt)])
        P = self.P
        PII = F @ P[:15, :15] @ F.T + Q
        P[:15, :15] = 0.5 * (PII + PII.T)
        P[:15, 15:] = F @ P[:15, 15:]
        P[15:, :15] = P[:15, 15:].T
        self.R, self.v, self.p = R1, v1, p1
        self.p_fe, self.v_fe = p1.copy(), v1.copy()                    # the propagated value is the first estimate
        return F

    def _correct(self, dx):
        self.R = exp_so3(dx[0:3]) @ self.R
        self.p, self.v, self.bg, self.ba = self.p + dx[3:6], self.v + dx[6:9], self.bg + dx[9:12], self.ba + dx[12:15]
        for c, cl in enumerate(self.clones):
            s = 15 + 6 * c
            cl[0] = exp_so3(dx[s:s + 3]) @ cl[0]
            cl[1] = cl[1] + dx[s + 3:s + 6]

    def _update(self, H, r, Rn):
        if len(r) > H.shape[1]:                                        # QR compression [@mourikis2007msckf, p. 5]
            Q1, T = qr(H, mode="economic")
            H, r, Rn = T, Q1.T @ r, Q1.T @ Rn @ Q1
        S = H @ self.P @ H.T + Rn
        K = np.linalg.solve(S, H @ self.P).T
        self._correct(K @ r)
        IKH = np.eye(len(self.P)) - K @ H
        P = IKH @ self.P @ IKH.T + K @ Rn @ K.T
        self.P = 0.5 * (P + P.T)          # rounding makes P asymmetric, and the asymmetry grows (ledger.md, D1)

    def update_pose(self, R_m, p_m, sig_th, sig_p):
        """Loose coupling: a pose from visual odometry as a direct measurement of (theta, p)."""
        r = np.r_[log_so3(R_m @ self.R.T), p_m - self.p]
        H = np.zeros((6, len(self.P)))
        H[:, :6] = np.eye(6)
        self._update(H, r, np.diag(np.r_[np.full(3, sig_th**2), np.full(3, sig_p**2)]))

    def update_position(self, p_m, sig_p, arm=None):
        """A position fix: p_m (3,) in the world frame in metres, with standard deviation sig_p, one number or (3,). arm (3,): where the
        antenna or prism that was measured sits in the body frame, m; None is the body origin. Left out, an arm of l metres is an error of up to l
        that turns with the body. For GNSS convert to the map first (fusion). The fix enters without a gate, so an outlier goes straight into the state."""
        H = np.zeros((3, len(self.P)))
        H[:, 3:6] = _I3
        r = p_m - self.p
        if arm is not None:
            l = self.R @ np.asarray(arm, float)
            H[:, :3], r = -hat(l), r - l                       # exp(theta) R arm = l + theta x l
        self._update(H, r, np.eye(3) * np.asarray(sig_p, float)**2)

    def clone(self, frame):
        n = len(self.P)
        J = np.zeros((6, n))
        J[:, :6] = np.eye(6)
        self.P = np.block([[self.P, self.P @ J.T], [J @ self.P, J @ self.P @ J.T]])
        self.clones.append([self.R.copy(), self.p.copy(), self.R.copy(), self.p_fe.copy(), frame, self.step])

    def _feature_rows(self, obs, keep_meas):
        """Residual and Jacobians of one feature track [(frame, z)] (eq-msckf-meas): triangulate with the current
        clone estimates, linearise each clone at its first estimate when fej, project onto the left null space."""
        cam, RCB = self.cam, self.cam.T_BC[:3, :3].T
        idx = {cl[4]: c for c, cl in enumerate(self.clones)}
        obs = [(f, z) for f, z in obs if f in idx]
        if len(obs) < 2:
            return None
        cs = [idx[f] for f, _ in obs]
        Z = np.array([z for _, z in obs])
        st = [o for o in range(len(obs)) if np.isfinite(Z[o, 2]) and Z[o, 0] - Z[o, 2] > 0.3]
        if not st:
            return None
        c0 = cs[st[0]]
        K, b = cam.K, cam.b
        d = Z[st[0], 0] - Z[st[0], 2]
        Zd = K[0, 0] * b / d
        Xc = np.array([(Z[st[0], 0] - K[0, 2]) / K[0, 0] * Zd, (Z[st[0], 1] - K[1, 2]) / K[1, 1] * Zd, Zd])
        X0 = self.clones[c0][0] @ (cam.T_BC[:3, :3] @ Xc + cam.T_BC[:3, 3]) + self.clones[c0][1]
        X = triangulate(cam, [self.clones[c][0] for c in cs], [self.clones[c][1] for c in cs], Z, X0)
        n = len(self.P)
        k = _native.load("msckf")
        if k is not None:
            cl, i = [self.clones[c] for c in cs], 2 if self.fej else 0      # i: where a clone keeps its linearisation point
            r, Hx, Hf = k.rows(cam.K, cam.b, cam.T_BC, [c[0] for c in cl], [c[1] for c in cl], [c[i] for c in cl],
                               [c[i + 1] for c in cl], Z, X, cam.sigma, [15 + 6 * c for c in cs], n)
            blocks, i = [], 0
            for c, z in zip(cs, Z if keep_meas else ()):
                j, s = i + (3 if np.isfinite(z[2]) else 2), 15 + 6 * c
                blocks.append((self.clones[c][5], Hx[i:j, s:s + 3], Hx[i:j, s + 3:s + 6], Hf[i:j]))
                i = j
            return *nullspace_project(Hx, Hf, r), X, blocks
        rows_r, rows_Hx, rows_Hf, blocks = [], [], [], []
        for c, z in zip(cs, Z):
            R, p, Rfe, pfe = self.clones[c][:4]
            zh = project(cam, R, p, X[None])[0][0]                     # residual at the current estimate
            Rl, pl = (Rfe, pfe) if self.fej else (R, p)
            _, _, Jz = project(cam, Rl, pl, X[None])
            A = RCB @ Rl.T
            Hth, Hp, Hf = Jz[0] @ A @ hat(X - pl), -Jz[0] @ A, Jz[0] @ A
            m = 3 if np.isfinite(z[2]) else 2
            Hx = np.zeros((m, n))
            Hx[:, 15 + 6 * c:18 + 6 * c], Hx[:, 18 + 6 * c:21 + 6 * c] = Hth[:m], Hp[:m]
            rows_r.append((z - zh)[:m]); rows_Hx.append(Hx); rows_Hf.append(Hf[:m])
            if keep_meas:
                blocks.append((self.clones[c][5], Hth[:m], Hp[:m], Hf[:m]))
        r, Hx, Hf = np.concatenate(rows_r) / cam.sigma, np.concatenate(rows_Hx) / cam.sigma, np.concatenate(rows_Hf) / cam.sigma
        Ho, ro = nullspace_project(Hx, Hf, r)
        if keep_meas:
            blocks = [(k, a / cam.sigma, b_ / cam.sigma, f / cam.sigma) for k, a, b_, f in blocks]
        return Ho, ro, X, blocks

    def camera(self, frame, ids, z, keep_meas=False):
        """An image: clone, add observations, update with every track that ended or would lose its oldest clone,
        then drop the oldest clone when there are more than n_clones."""
        self.clone(frame)
        seen = set(int(i) for i in ids)
        for i, zz in zip(ids, z):
            self.tracks.setdefault(int(i), []).append((frame, zz))
        oldest = self.clones[0][4] if len(self.clones) > self.n_clones else None
        done = [tr for tr, ob in self.tracks.items() if tr not in seen or (oldest is not None and ob[0][0] == oldest)]
        Hs, rs, offered = [], [], 0
        for tr in done:
            out = self._feature_rows(self.tracks.pop(tr), keep_meas)
            if out is None:
                continue
            Ho, ro, X, blocks = out
            offered += 1
            S = Ho @ self.P @ Ho.T + np.eye(len(ro))
            if ro @ np.linalg.solve(S, ro) > _chi2_ppf(self.chi2_p, len(ro)):
                continue
            Hs.append(Ho); rs.append(ro)
            if keep_meas:
                self.meas.append((tr, X, blocks))
        self.gate.append((offered, len(Hs)))
        if Hs:
            H, r = np.concatenate(Hs), np.concatenate(rs)
            self._update(H, r, np.eye(len(r)))
        if len(self.clones) > self.n_clones:
            keep = np.r_[np.arange(15), np.arange(21, len(self.P))]
            self.P = self.P[np.ix_(keep, keep)]
            f0 = self.clones.pop(0)[4]
            for tr in self.tracks:
                self.tracks[tr] = [o for o in self.tracks[tr] if o[0] != f0]

    def state(self):
        return State(self.R.copy(), self.p.copy(), self.v.copy(), self.bg.copy(), self.ba.copy())


def run_msckf(frames, cam, x0, P0, imu, noise=Noise(), n_clones=10, fej=True, record_until=None):
    """MSCKF over frames [(t, ids, z)] with imu = (t, gyro, acc). Returns times, States and the 6 x 6 (theta, p)
    covariance at every frame, and the filter (with its records when record_until, in seconds, is given). filter.gate has
    the tracks offered and used at every image. A right filter uses about chi2_p of them (87 % on EuRoC V2_01); below
    half it warns, because the state is then wrong by more than P says and the poses rest on the IMU.
    fej as in Filter."""
    frames = list(frames)
    check_input(frames, cam, imu)
    t_imu, gyro, acc = imu
    f = Filter(x0, P0, noise, cam, n_clones, fej, record=record_until is not None)
    ts, xs, Ps = [], [], []
    for n_, (t, ids, z) in enumerate(frames):
        for s in imu_steps(t_imu, gyro, acc, ts[-1], t) if ts else ():
            f.propagate_interval(*s)
        keep = record_until is not None and t - frames[0][0] <= record_until
        f.camera(n_, ids, z, keep_meas=keep)
        if record_until is not None and not keep:
            f.record = False
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:6, :6].copy())
    offered, used = np.sum(f.gate, 0) if f.gate else (0, 0)
    if not used and len(frames) > 10:
        warnings.warn("no track was ever used, so the poses are the IMU's alone. Do the tracks have stereo matches (u_R)? Are left and right "
                      "swapped?", RuntimeWarning, stacklevel=2)
    elif offered >= 20 and used < 0.5 * offered:
        warnings.warn(f"the gate refused {offered - used} of {offered} tracks: the state is wrong by more than its covariance "
                      "says, often from the start velocity or the extrinsics", RuntimeWarning, stacklevel=2)
    return np.array(ts), xs, np.array(Ps), f


def run_loose(poses, x0, P0, imu, noise=Noise(), sig_th=0.01, sig_p=0.02, cov=False):
    """Loosely coupled EKF: IMU propagation, updated by visual-odometry body poses [(t, R, p)] in the same world. Returns
    times and States; with cov=True also the 6 x 6 (theta, p) covariance at every pose, as run_msckf does. The filter takes
    the errors of the poses as independent. Those of visual odometry are not, so the covariance is then too small."""
    poses = list(poses)
    check_input(poses, imu=imu)
    t_imu, gyro, acc = imu
    f = Filter(x0, P0, noise, fej=False)                         # the poses measure position and yaw
    ts, xs, Ps = [], [], []
    for t, R, p in poses:
        for s in imu_steps(t_imu, gyro, acc, ts[-1], t) if ts else ():
            f.propagate_interval(*s)
        f.update_pose(R, p, sig_th, sig_p)
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:6, :6].copy())
    return (np.array(ts), xs, np.array(Ps)) if cov else (np.array(ts), xs)


# ---------------------------------------------------------------- observability (eq-obs-matrix)

def obs_matrix(Phis, meas):
    """Observability matrix M = [H_k Phi(k, 0)] of the IMU state at step 0 and the features (eq-obs-matrix)
    [@carlone2026handbook, pdf p. 340, eq. 11.50]. Phis: propagation Jacobians per IMU step (15 x 15); meas: per
    feature (id, X, [(imu step k, H_theta, H_p, H_f)]). Columns: 15 IMU-state columns, then 3 per feature."""
    steps = sorted({k for _, _, bl in meas for k, *_ in bl})
    acc, Phi_k, j = {}, np.eye(15), 0
    for k in range(max(steps) + 1):
        if k in steps:
            acc[k] = Phi_k.copy()
        if k < len(Phis):
            Phi_k = Phis[k] @ Phi_k
    rows = []
    nf = len(meas)
    for fi, (_, _, bl) in enumerate(meas):
        for k, Hth, Hp, Hf in bl:
            row = np.zeros((len(Hth), 15 + 3 * nf))
            row[:, :15] = Hth @ acc[k][0:3] + Hp @ acc[k][3:6]
            row[:, 15 + 3 * fi:18 + 3 * fi] = Hf
            rows.append(row)
    return np.concatenate(rows)


def null_basis(R0, p0, v0, feats):
    """The four unobservable directions of the linearised VIO at a state (eq-nullspace-vio): three global
    translations and the rotation about gravity, in the filter's error order, with 3 rows per feature
    [@huang2014towards, pdf p. 3, eq. 21; @carlone2026handbook, pdf p. 340, eq. 11.51]."""
    nf = len(feats)
    N = np.zeros((15 + 3 * nf, 4))
    N[3:6, :3] = _I3
    N[0:3, 3] = GW
    N[3:6, 3] = -hat(p0) @ GW
    N[6:9, 3] = -hat(v0) @ GW
    for i, X in enumerate(feats):
        N[15 + 3 * i:18 + 3 * i, :3] = _I3
        N[15 + 3 * i:18 + 3 * i, 3] = -hat(X) @ GW
    return N


def truth_records(sim, meas):
    """Propagation Jacobians and measurement blocks of the same features evaluated at the true states, for the
    ideal observability matrix."""
    Phis = []
    k_max = max(k for _, _, bl in meas for k, *_ in bl)
    h = 0.5 * sim.dt
    for k in range(k_max):                       # the two half steps of Filter.propagate_interval, at the truth
        F = []
        for j in (k, k + 1):
            Fh = np.eye(15)
            Ra = sim.acc_w[j] - GW
            Fh[6:9, 0:3], Fh[3:6, 0:3], Fh[3:6, 6:9] = -hat(Ra * h), -hat(0.5 * Ra * h**2), _I3 * h
            Fh[0:3, 9:12] = -sim.R[j] * h
            Fh[3:6, 12:15], Fh[6:9, 12:15] = -0.5 * sim.R[j] * h**2, -sim.R[j] * h
            F.append(Fh)
        Phis.append(F[1] @ F[0])
    out = []
    cam, RCB = sim.cam, sim.cam.T_BC[:3, :3].T
    for tr, _, bl in meas:
        X = sim.L[tr]
        nb = []
        for k, Hth, *_ in bl:
            R, p = sim.R[k], sim.p[k]
            _, _, Jz = project(cam, R, p, X[None])
            A = RCB @ R.T
            m = len(Hth)
            nb.append((k, (Jz[0] @ A @ hat(X - p))[:m] / cam.sigma, (-Jz[0] @ A)[:m] / cam.sigma, (Jz[0] @ A)[:m] / cam.sigma))
        out.append((tr, X, nb))
    return Phis, out
