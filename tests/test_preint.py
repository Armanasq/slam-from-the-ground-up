"""Chapter 19 checks of slamfoundry.preint against answers that do not come from its recursion: hand-derived covariances for
a body that does not turn, Forster et al.'s batch sums (eqs. 42-43) built as one linear map, scipy's rotations,
central differences, and slamfoundry.imu's world-frame integration."""
import numpy as np
from scipy.spatial.transform import Rotation
from slamfoundry import imu, lie, preint

rng = np.random.default_rng(19)
DT, SG, SA = 0.005, 1.7e-4, 2.0e-3


def test_no_rotation_closed_form():
    # w = b_g exactly, constant specific force a, n intervals from n + 1 samples; sample m is held over its cell
    # (H_m = dt, the end samples dt/2), centred on t_m = m dt; each sample's noise has variance s^2 / dt. By hand:
    # Delta R = I, Delta v = a T, Delta p = a T^2 / 2, Sigma_phiphi = sum_m sg^2 / dt H_m^2 = sg^2 (T - dt / 2). The
    # rotation noise of cell m reaches the stamps after it, and its own stamp through the part of the cell before it,
    # so delta v = -[a]x sum_m c_m eta_m with c_m = H_m (T - t_m - h+_m + h-_m): c_0 = dt/2 (T - dt/2), c_m = dt (T - m dt),
    # c_n = dt^2 / 4. Sigma_vv = sa^2 (T - dt/2) I + sg^2 / dt sum_m c_m^2 (|a|^2 I - a a^T) with sum_m c_m^2 / dt =
    # dt^3 (sum_{j<n} j^2 + (n - 1/2)^2 / 4 + 1/16), and Sigma_phiv = sg^2 / dt sum_m H_m c_m [a]x
    # = sg^2 dt^2 (n (n - 1) / 2 + (n - 1/2) / 4 + 1/8) [a]x
    n, a, bg, ba = 80, np.array([0.3, -9.7, 1.2]), np.array([0.01, -0.02, 0.03]), np.array([0.1, 0.0, -0.2])
    p = preint.preintegrate(np.tile(bg, (n + 1, 1)), np.tile(a + ba, (n + 1, 1)), DT, bg, ba, noise=(SG, SA))
    T = n * DT
    assert np.allclose(p.dR, np.eye(3), atol=1e-15)
    assert np.allclose(p.dv, a * T, atol=1e-13) and np.allclose(p.dp, a * T ** 2 / 2, atol=1e-13)
    S = p.cov
    M2 = DT ** 3 * ((n - 1) * n * (2 * n - 1) / 6 + (n - 0.5) ** 2 / 4 + 1 / 16)
    assert np.allclose(S[:3, :3], SG ** 2 * (T - DT / 2) * np.eye(3), rtol=1e-12, atol=0)
    Svv = SA ** 2 * (T - DT / 2) * np.eye(3) + SG ** 2 * M2 * (a @ a * np.eye(3) - np.outer(a, a))
    assert np.allclose(S[3:6, 3:6], Svv, rtol=1e-12, atol=1e-22)
    M1 = DT ** 2 * (n * (n - 1) / 2 + (n - 0.5) / 4 + 1 / 8)
    assert np.allclose(S[:3, 3:6], SG ** 2 * M1 * lie.hat(a), rtol=1e-12, atol=1e-22)


def test_accelerometer_only_position():
    # sigma_g = 0: the accelerometer noise of cell m (length H_m, centre c_m, variance sa^2 / dt) moves the end position
    # by R eta H_m (T - c_m) and the velocity by R eta H_m, so Sigma_pp = sa^2 / dt sum_m H_m^2 (T - c_m)^2 I and
    # Sigma_vp = sa^2 / dt sum_m H_m^2 (T - c_m) I;
    # cells: [0, dt/2] centred dt/4, [m dt - dt/2, m dt + dt/2] centred m dt, [T - dt/2, T] centred T - dt/4
    n = 60
    p = preint.preintegrate(rng.normal(0, 1, (n + 1, 3)), rng.normal(0, 5, (n + 1, 3)), DT, np.zeros(3), np.zeros(3), noise=(0.0, SA))
    T = n * DT
    H = np.r_[DT / 2, np.full(n - 1, DT), DT / 2]
    c = np.r_[DT / 4, np.arange(1, n) * DT, T - DT / 4]
    assert np.allclose(p.cov[6:9, 6:9], SA ** 2 / DT * np.sum(H ** 2 * (T - c) ** 2) * np.eye(3), rtol=1e-12, atol=1e-20)
    assert np.allclose(p.cov[3:6, 6:9], SA ** 2 / DT * np.sum(H ** 2 * (T - c)) * np.eye(3), rtol=1e-12, atol=1e-20)


def test_recursion_equals_batch_sums():
    # The batch form (Forster eqs. 42-43 for the centred hold) written as one linear map G from all 6 (n + 1) sample
    # noises to (phi, v, p), built from rotation products, not from the recursion's A and B; cov = G Q G^T. Cell m has
    # h-_m before its stamp and h+_m after; R_m is Delta R at stamp m, E_m = R_m Exp(w_m h+_m) at the cell's end.
    n = 40
    w, f = rng.normal(0, 1.0, (n + 1, 3)), rng.normal([9.8, 0, 0], 2.0, (n + 1, 3))
    p = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    hm, hp = np.r_[0, np.full(n, DT / 2)], np.r_[np.full(n, DT / 2), 0]
    H = hm + hp
    Rk = [lie.exp_so3(w[0] * hm[0])]
    for k in range(n):
        Rk.append(Rk[-1] @ lie.exp_so3(w[k] * hp[k]) @ lie.exp_so3(w[k + 1] * hm[k + 1]))
    E = [Rk[m] @ lie.exp_so3(w[m] * hp[m]) for m in range(n + 1)]

    def phi_at(Rt, k):                                 # d(delta phi at a rotation Rt after cell k-1) / d(noise)
        out = np.zeros((3, 6 * (n + 1)))
        for m in range(k):
            out[:, 6 * m:6 * m + 3] = (E[m].T @ Rt).T @ lie.jr_so3(w[m] * H[m]) * H[m]
        return out
    G = np.zeros((9, 6 * (n + 1)))
    dv = np.zeros((3, 6 * (n + 1)))
    for k in range(n + 1):
        phk = phi_at(Rk[k], k)
        phk[:, 6 * k:6 * k + 3] = lie.jr_so3(w[k] * hm[k]) * hm[k]
        A = Rk[k] @ lie.hat(f[k])
        G[6:9] += dv * H[k] - 0.5 * A @ phk * H[k] ** 2
        G[6:9, 6 * k + 3:6 * k + 6] += 0.5 * Rk[k] * H[k] ** 2
        dv = dv - A @ phk * H[k]
        dv[:, 6 * k + 3:6 * k + 6] += Rk[k] * H[k]
    G[:3], G[3:6] = phi_at(E[n], n + 1), dv
    Q = np.kron(np.eye(n + 1), np.diag([SG ** 2 / DT] * 3 + [SA ** 2 / DT] * 3))
    S = G @ Q @ G.T
    assert np.allclose(p.cov, S, rtol=1e-10, atol=1e-12 * np.abs(S).max())


def test_constant_rate_rotation_is_exact():
    w = np.array([0.4, -1.1, 0.7])
    p = preint.preintegrate(np.tile(w, (101, 1)), np.zeros((101, 3)), DT, np.zeros(3), np.zeros(3))
    assert np.allclose(p.dR, Rotation.from_rotvec(w * 0.5).as_matrix(), atol=1e-13)


def test_bias_jacobians_against_central_differences():
    n = 50
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([9.8, 0, 0], 2.0, (n, 3))
    bg, ba = np.array([0.02, -0.05, 0.08]), np.array([0.1, -0.2, 0.05])
    p = preint.preintegrate(w, f, DT, bg, ba)
    so3 = (lambda X, d: X + d, lambda Y, Y0: lie.log_so3(Y0.T @ Y))
    eu = (lambda X, d: X + d, lambda Y, Y0: Y - Y0)
    num = lambda fn, X, pm: lie.numdiff(fn, X, pm[0], pm[1], 3)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, b, ba).dR, bg, so3), p.dR_dbg, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, b, ba).dv, bg, eu), p.dv_dbg, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, b, ba).dp, bg, eu), p.dp_dbg, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, bg, b).dv, ba, eu), p.dv_dba, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, bg, b).dp, ba, eu), p.dp_dba, atol=1e-8)


def test_predict_equals_world_frame_integration_and_residual_is_zero():
    n = 70
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([0, 0, 9.8], 2.0, (n, 3))
    bg, ba = np.array([0.02, -0.05, 0.08]), np.array([0.1, -0.2, 0.05])
    R0, v0, p0 = Rotation.random(random_state=3).as_matrix(), np.array([0.5, -1.0, 0.2]), np.array([1.0, 2.0, 3.0])
    Rs, vs, ps = imu.strapdown(R0, v0, p0, w, f, DT, bg=bg, ba=ba)
    pim = preint.preintegrate(w, f, DT, bg, ba)
    Rj, vj, pj = preint.predict(R0, v0, p0, pim, bg, ba)
    assert np.allclose(Rj, Rs[-1], atol=1e-12) and np.allclose(vj, vs[-1], atol=1e-12) and np.allclose(pj, ps[-1], atol=1e-12)
    assert np.abs(preint.residual(R0, v0, p0, Rj, vj, pj, pim, bg, ba)).max() < 1e-12


def test_walk_extends_without_changing_the_9x9_block():
    n = 30
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([9.8, 0, 0], 2.0, (n, 3))
    p9 = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    p15 = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA), walk=(0.0, 0.0))
    assert np.allclose(p15.cov[:9, :9], p9.cov, rtol=1e-13, atol=0) and np.abs(p15.cov[9:]).max() == 0
    pw = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA), walk=(2e-5, 3e-3))
    assert np.allclose(pw.cov[9:12, 9:12], (2e-5) ** 2 * (n - 1) * DT * np.eye(3))   # n samples, n - 1 intervals
    assert np.all(np.linalg.eigvalsh(pw.cov[:9, :9] - p9.cov) > -1e-20)   # a drifting bias only adds uncertainty


def test_preintegration_is_second_order_against_closed_form():
    """The closed-form motion of tests/test_imu.py (fixed-axis turn at 1 + 0.8 sin 3t, constant world acceleration),
    preintegrated over [0, T] from the samples at both ends and predicted from the true state at 0: O(dt^2), as the
    centred hold makes it (bounds as in tests/test_imu.py); a forward hold lags half a sample, O(dt)."""
    from test_imu import _turn_and_accelerate
    R0, v0, p0, aW = Rotation.from_rotvec([0.2, -0.4, 0.3]).as_matrix(), np.array([0.5, 0, -0.2]), np.ones(3), np.array([0.3, -0.2, 0.1])
    errs = []
    for dt in (0.005, 0.0025):
        n = int(round(1.0 / dt))
        t = np.arange(n + 1) * dt
        w, f, _, _, _ = _turn_and_accelerate(t, R0, v0, p0, aW)
        pim = preint.preintegrate(w, f, dt, np.zeros(3), np.zeros(3))
        _, _, Rt, vt, pt = _turn_and_accelerate(np.array([pim.dt]), R0, v0, p0, aW)
        Rj, vj, pj = preint.predict(R0, v0, p0, pim, np.zeros(3), np.zeros(3))
        e = (np.linalg.norm(lie.log_so3(Rt[0].T @ Rj)), np.linalg.norm(vj - vt[0]), np.linalg.norm(pj - pt[0]))
        assert abs(pim.dt - 1.0) < 1e-12 and e[0] < 2 * dt ** 2 and e[1] < 20 * dt ** 2 and e[2] < 20 * dt ** 2, (dt, e)
        errs.append(e)
    assert all(a / b > 3.0 for a, b in zip(*errs)), errs


def test_persistent_cov():
    # body that does not turn, a = 0: a constant force error d leaves (0, d T, d T^2 / 2), a constant rate error e leaves
    # phi = -e T (magnitude e T): the added blocks by hand
    n, T, sr, sa = 40, 40 * DT, 1e-3, 0.07
    p = preint.preintegrate(np.zeros((n + 1, 3)), np.zeros((n + 1, 3)), DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    add = preint.persistent_cov(p, sr, sa) - p.cov
    want = np.zeros((9, 9))
    want[:3, :3] = (sr * T) ** 2 * np.eye(3)
    want[3:, 3:] = sa ** 2 * np.kron([[T ** 2, T ** 3 / 2], [T ** 3 / 2, T ** 4 / 4]], np.eye(3))
    assert np.allclose(add, want, rtol=1e-9, atol=1e-15)
    # a turning body: draws of a constant error integrated with preintegrate itself
    w, a = rng.normal(0, 0.5, (n + 1, 3)), rng.normal(0, 3, (n + 1, 3)) + [0, 0, 9.8]
    p = preint.preintegrate(w, a, DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    N = 4000
    q = preint.preintegrate(w + rng.normal(0, sr, (N, 1, 3)), a + rng.normal(0, sa, (N, 1, 3)), DT, np.zeros((N, 3)), np.zeros((N, 3)))
    e = np.concatenate([lie.log_so3(p.dR.T @ q.dR[i])[None] for i in range(N)])
    e = np.concatenate([e, q.dv - p.dv, q.dp - p.dp], axis=1)
    add = preint.persistent_cov(p, sr, sa) - p.cov
    m = (e @ np.linalg.pinv(add, rcond=1e-10) * e).sum(1).mean()          # rank 6: phi and v follow from six numbers
    assert abs(m - 6) < 5 * np.sqrt(12 / N)
