"""Tests of slamfoundry.vio against independent answers: finite differences, slamfoundry.lie and slamfoundry.preint, hand
calculations, and the exact truth of the simulator."""
import contextlib
import warnings

import numpy as np
import pytest
from scipy.linalg import subspace_angles
from slamfoundry import _native, vio, preint as pre
from slamfoundry.lie import exp_so3, jr_so3, log_so3


def test_body_rate_matches_rotation_derivative():
    t, h = 3.0, 1e-6
    _, _, _, R, wb = vio.trajectory(np.array([t - h, t + h]))
    assert np.abs(log_so3(R[0].T @ R[1]) / (2 * h) - vio.trajectory(np.array([t]))[4][0]).max() < 1e-8


def test_fast_exp_log_match_lie():
    rng = np.random.default_rng(0)
    w = np.r_[rng.normal(0, 1, (20, 3)), rng.normal(0, 1e-6, (5, 3))]
    assert np.abs(vio._exp(w) - exp_so3(w)).max() < 1e-12
    R = exp_so3(w)
    assert max(np.abs(vio._log(r) - log_so3(r)).max() for r in R) < 1e-10


def test_imu_residual_equals_preint():
    rng = np.random.default_rng(1)
    pim = pre.preintegrate(rng.normal(0, 0.3, (40, 3)), rng.normal([0, 0, 9.8], 0.5, (40, 3)), 0.005,
                           np.full(3, 0.01), np.full(3, 0.02))
    Ri, Rj = exp_so3(rng.normal(0, 1, 3)), exp_so3(rng.normal(0, 1, 3))
    a = (Ri, rng.normal(size=3), rng.normal(size=3), Rj, rng.normal(size=3), rng.normal(size=3), pim,
         np.full(3, 0.012), np.full(3, 0.025))
    assert np.abs(vio.imu_residual(*a) - pre.residual(*a)).max() < 1e-12


def _random_factor(rng, spread, turn):
    """Two states and a preintegration that disagree by about `spread`, at biases away from the ones it was made with."""
    n = 20
    pim = pre.preintegrate(rng.normal(0, 0.6, (n, 3)), rng.normal([0, 0, 9.8], 1.0, (n, 3)), 0.005, rng.normal(0, 0.05, 3),
                           rng.normal(0, 0.1, 3), noise=(1e-4, 2e-3))
    xi = vio.State(exp_so3(rng.normal(0, turn, 3)), *rng.normal(size=(2, 3)), pim.bg + spread * rng.normal(size=3),
                   pim.ba + spread * rng.normal(size=3))
    Rj, vj, pj = pre.predict(xi.R, xi.v, xi.p, pim, xi.bg, xi.ba)
    return xi, vio.State(Rj @ exp_so3(spread * rng.normal(size=3)), pj + spread * rng.normal(size=3),
                         vj + spread * rng.normal(size=3), xi.bg, xi.ba), pim


@pytest.mark.parametrize("spread", [0.0, 1e-7, 1e-4, 1e-2, 0.5])
def test_exact_imu_jacobian_against_central_differences(spread):
    """Largest difference at most 1e-6 (design, row 2.5), from residuals of zero to half a radian."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        a = _random_factor(rng, spread, 1.0)
        (r, J), (r0, J0) = vio._imu_jac_exact(*a), vio._imu_jac(*a)
        assert np.abs(r - r0).max() < 1e-13
        assert np.abs(J - J0).max() < 1e-6


def _gtsam_factor(seed, spread):
    """A GTSAM CombinedImuFactor on random IMU data with the same preintegration as a slamfoundry Preint, and two states."""
    import gtsam
    rng = np.random.default_rng(seed)
    I3, B = np.eye(3), gtsam.imuBias.ConstantBias
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(9.81)
    for f in ("setAccelerometerCovariance", "setGyroscopeCovariance", "setIntegrationCovariance", "setBiasAccCovariance",
              "setBiasOmegaCovariance"):
        getattr(p, f)(I3)                                         # unit noise: a whitening that loses no digits
    bg, ba = rng.normal(0, 0.05, 3), rng.normal(0, 0.1, 3)
    pim = gtsam.PreintegratedCombinedMeasurements(p, B(ba, bg))
    for w, a in zip(rng.normal(0, 0.6, (20, 3)), rng.normal([0, 0, 9.8], 1.0, (20, 3))):
        pim.integrateMeasurement(a, w, 0.05)
    # GTSAM corrects (theta, p, v) linearly in the bias, so one unit step reads its bias Jacobians without truncation
    T, g = pim.deltaTij(), np.array([0, 0, -9.81])

    def corrected(dba, dbg):
        s = pim.predict(gtsam.NavState(), B(ba + dba, bg + dbg))
        return np.r_[gtsam.Rot3.Logmap(s.attitude()), s.position() - 0.5 * g * T**2, s.velocity() - g * T]
    h = 1e-2
    H = np.array([(corrected(*(h * e.reshape(2, 3))) - corrected(*(-h * e.reshape(2, 3)))) / (2 * h) for e in np.eye(6)]).T
    dR = pim.deltaRij().matrix()
    mine = pre.Preint(dR, pim.deltaVij(), pim.deltaPij(), T, bg, ba, jr_so3(log_so3(dR)) @ H[:3, 3:], H[6:, 3:], H[6:, :3],
                      H[3:6, 3:], H[3:6, :3], None)
    xi = vio.State(exp_so3(rng.normal(0, 1, 3)), *rng.normal(size=(2, 3)), bg, ba)
    Rj, vj, pj = pre.predict(xi.R, xi.v, xi.p, mine, bg, ba)
    xj = vio.State(Rj @ exp_so3(spread * rng.normal(size=3)), pj + spread * rng.normal(size=3), vj + spread * rng.normal(size=3),
                   bg + spread * rng.normal(size=3), ba + spread * rng.normal(size=3))
    return gtsam.CombinedImuFactor(1, 2, 3, 4, 5, 6, pim), pim, mine, xi, xj


@pytest.mark.parametrize("spread", [0.0, 1e-5, 1e-4, 1e-3, 0.3])        # 1e-4 rad: the smallest angle off the series
def test_exact_imu_jacobian_against_gtsam(spread):
    """At most 1e-9 from GTSAM's CombinedImuFactor (design, row 2.5). GTSAM's error is e = (theta, p, v) of the predicted
    state in the frame of state j: e_theta = -r_phi, e_p = -C r_p, e_v = -C r_v with C = R_j^T R_i, so its Jacobian also
    holds the turn of C. Its pose step is (theta, R^T dp), its bias (b_a, b_g). Taken at the biases of the
    preintegration, where the two libraries' bias corrections agree to first order."""
    gtsam = pytest.importorskip("gtsam")
    for seed in range(10):
        f, pim, mine, xi, xj = _gtsam_factor(seed, spread)
        r, J = vio._imu_jac_exact(xi, xj, mine)
        v = gtsam.Values()
        for k, x in ((1, xi), (3, xj)):
            v.insert(k, gtsam.Pose3(gtsam.Rot3(x.R), x.p)); v.insert(k + 1, x.v)
            v.insert(4 + (k + 1) // 2, gtsam.imuBias.ConstantBias(x.ba, x.bg))
        Rw = gtsam.noiseModel.Gaussian.Covariance(pim.preintMeasCov()).R()
        A, b = (np.linalg.solve(Rw, x) for x in f.linearize(v).jacobian())     # unwhitened; columns in key order, b = -e
        C, hat = xj.R.T @ xi.R, vio.hat
        P = np.zeros((9, 24))                                     # GTSAM's error from ours, in our columns
        for rows, src in ((slice(3, 6), slice(6, 9)), (slice(6, 9), slice(3, 6))):         # p, v
            P[rows] = -C @ J[src]
            P[rows, :3] += C @ hat(r[src])
            P[rows, 15:18] -= hat(C @ r[src])
        P[:3] = -J[:3]
        want = np.zeros((9, 30))                                   # b_j enters only the bias rows
        want[:, 0:3], want[:, 3:6], want[:, 6:9] = P[:, 0:3], P[:, 3:6] @ xi.R, P[:, 6:9]
        want[:, 9:12], want[:, 12:15], want[:, 15:18] = P[:, 15:18], P[:, 18:21] @ xj.R, P[:, 21:24]
        want[:, 18:21], want[:, 21:24] = P[:, 12:15], P[:, 9:12]
        e = np.r_[-r[:3], -C @ r[6:9], -C @ r[3:6]]
        assert np.abs(b[:9] + e).max() < 1e-9
        assert np.abs(A[:9] - want).max() < 1e-9


def test_projection_jacobians_against_finite_differences():
    cam = vio.default_cam()
    R, p, X = exp_so3([0.1, -0.2, 0.3]), np.array([0.2, 0.1, -0.1]), np.array([[4.0, 0.5, 0.3]])
    z, Xc, J = vio.project(cam, R, p, X)
    num = np.zeros((3, 3))
    for i in range(3):
        d = np.zeros(3); d[i] = 1e-6
        num[:, i] = (vio.project(cam, R, p, X + R @ cam.T_BC[:3, :3] @ d)[0][0] - z[0]) / 1e-6   # step along camera axis i
    assert np.abs(num - J[0]).max() < 1e-3 * np.abs(J[0]).max()


def test_nullspace_projection_removes_the_feature():
    rng = np.random.default_rng(2)
    Hf, Hx, r = rng.normal(size=(6, 3)), rng.normal(size=(6, 12)), rng.normal(size=6)
    Ho, ro = vio.nullspace_project(Hx, Hf, r)
    Q, _ = np.linalg.qr(Hf, mode="complete")
    assert Ho.shape == (3, 12) and ro.shape == (3,)
    assert np.allclose(Q[:, 3:].T @ Hf, 0, atol=1e-12)
    # the projected residual's norm is the residual's part outside the column space of Hf
    P = np.eye(6) - Hf @ np.linalg.pinv(Hf)
    assert abs(np.linalg.norm(ro) - np.linalg.norm(P @ r)) < 1e-12


def test_align_hand_example():
    pim = pre.preintegrate(np.zeros((101, 3)), np.tile([2.0, 0.0, 9.81], (101, 1)), 0.005, np.zeros(3), np.zeros(3))
    out = vio.align(np.tile(np.eye(3), (3, 1, 1)), np.array([[0, 0, 0], [0.125, 0, 0], [0.5, 0, 0.0]]), [pim, pim],
                    np.zeros(3), g=vio.GW)
    assert abs(out["s"] - 2) < 1e-9
    assert np.abs(out["v"][:, 0] - [0, 1, 2]).max() < 1e-9


def test_gravity_rotation():
    g = np.array([0.3, -9.5, 2.0])
    assert np.abs(vio.gravity_rotation(g) @ g - [0, 0, -np.linalg.norm(g)]).max() < 1e-12


def test_observability_null_space_at_truth():
    sim = vio.simulate(4.0, seed=1)
    fr = [(k * sim.dt, i, z) for k, i, z in sim.frames]
    _, _, _, f = vio.run_msckf(fr, sim.cam, vio.sim_state(sim, 0), np.eye(15) * 1e-6, (sim.t, sim.gyro, sim.acc),
                               fej=True, record_until=2.0)
    Phis, meas = vio.truth_records(sim, f.meas)
    M = vio.obs_matrix(Phis, meas)
    N = vio.null_basis(sim.R[0], sim.p[0], sim.v[0], [X for _, X, _ in meas])
    assert np.abs(M @ N).max() < 1e-9 * np.abs(M).max()
    _, sv, Vt = np.linalg.svd(M)
    assert subspace_angles(Vt[-4:].T, N).max() < 1e-6


def test_simulated_truth_is_second_order_against_the_analytic_trajectory():
    """vio.simulate integrates the true samples of trajectory() with the IMU hold; the result must track the analytic
    motion to O(dt^2) (centred hold), so the error falls by about 4 when the rate doubles. A forward hold lags half a
    sample: O(dt), a ratio near 2."""
    errs = []
    for hz in (200.0, 400.0):
        sim = vio.simulate(2.0, imu_hz=hz, noise=None, sigma_px=0.0, walk=False, n_landmarks=10)
        k = len(sim.t) - 1
        p, v, _, R, _ = vio.trajectory(sim.t[k:k + 1])
        errs.append((np.linalg.norm(log_so3(R[0].T @ sim.R[k])), np.linalg.norm(sim.v[k] - v[0]),
                     np.linalg.norm(sim.p[k] - p[0])))
    assert all(a / b > 3.0 for a, b in zip(*errs)), errs


def test_noise_free_simulation_is_reproduced_by_preintegration_and_the_filter():
    """The simulator, slamfoundry.preint (via imu_between) and the filter's propagation share one hold, so with noise-free
    samples the IMU factor is zero at the truth and the filter lands on the truth at the next frame."""
    sim = vio.simulate(1.0, noise=None, sigma_px=0.0, walk=False, n_landmarks=10)
    imu = (sim.t, sim.gyro, sim.acc)
    k0, k1 = sim.frames[1][0], sim.frames[3][0]
    xi, xj = vio.sim_state(sim, k0), vio.sim_state(sim, k1)
    pim = vio.imu_between(*imu, sim.t[k0], sim.t[k1], xi.bg, xi.ba, vio.Noise())
    assert np.abs(pre.residual(xi.R, xi.v, xi.p, xj.R, xj.v, xj.p, pim, xi.bg, xi.ba)).max() < 1e-10
    f = vio.Filter(xi, np.eye(15) * 1e-6, vio.Noise())
    for k in range(k0, k1):
        f.propagate_interval(sim.gyro[k], sim.acc[k], sim.gyro[k + 1], sim.acc[k + 1], sim.dt)
    assert np.linalg.norm(log_so3(f.R.T @ xj.R)) < 1e-10 and np.abs(f.p - xj.p).max() < 1e-10
    assert np.abs(f.v - xj.v).max() < 1e-10


def test_marginalisation_keeps_exactly_the_batch_information():
    """Linear-Gaussian bookkeeping of eq-schur-marg: at a fixed linearisation point the information the window holds
    after marginalising the oldest keyframe (its prior plus the factors it keeps, landmarks eliminated) must equal the
    batch information of all factors before marginalisation with that keyframe and every landmark eliminated (the
    Schur complement, computed here directly). Observations of a marginalised landmark that stay in the window as
    factors are counted twice, once inside the prior, and make the window more confident than the batch."""
    sim = vio.simulate(1.2, noise=None, sigma_px=0.0, walk=False, seed=4)
    imu = (sim.t, sim.gyro, sim.acc)
    w = vio.Window(sim.cam, vio.Noise(), n_win=100, iters=2)
    for n_, (k, ids, z) in enumerate(sim.frames[:5]):
        x = vio.sim_state(sim, k)
        pim = None if n_ == 0 else vio.imu_between(*imu, sim.t[sim.frames[n_ - 1][0]], sim.t[k], w.X[-1].bg,
                                                     w.X[-1].ba, vio.Noise())
        w.add(sim.t[k], ids, z, pim, x)
        if n_ == 0:
            w.set_prior([1e-3] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)

    def info(drop):                         # Schur complement of the window's normal equations onto the kept states
        Hcc, _, Hll, _, Hcl, _, _ = w._system()
        nl = len(Hll)
        H = np.zeros((len(Hcc) + 3 * nl,) * 2)
        H[:len(Hcc), :len(Hcc)], H[:len(Hcc), len(Hcc):] = Hcc, Hcl
        H[len(Hcc):, :len(Hcc)] = Hcl.T
        for i in range(nl):
            H[len(Hcc) + 3 * i:len(Hcc) + 3 * i + 3, len(Hcc) + 3 * i:len(Hcc) + 3 * i + 3] = Hll[i]
        m = np.r_[np.arange(drop), np.arange(len(Hcc), len(H))]
        k = np.setdiff1d(np.arange(len(H)), m)
        return H[np.ix_(k, k)] - H[np.ix_(k, m)] @ np.linalg.solve(H[np.ix_(m, m)], H[np.ix_(m, k)])

    batch = info(15)
    shared = sum(kk in w.L for kk in w.obs[0][0] for keys, _ in w.obs[1:] if kk in keys)
    w.marginalize()
    after = info(0)
    assert shared > 0                                       # the case under test: landmarks that continue
    assert np.abs(after - batch).max() < 1e-6 * np.abs(batch).max(), np.abs(after - batch).max() / np.abs(batch).max()


def test_filter_interval_jacobian_against_central_differences():
    """Phi of Filter.propagate_interval (both half steps, without FEJ) against central differences of its mean in the
    filter's error state (theta, p, v, b_g, b_a), R = Exp(theta) R_hat."""
    rng = np.random.default_rng(5)
    x0 = vio.State(exp_so3(rng.normal(0, 1, 3)), rng.normal(size=3), rng.normal(size=3), rng.normal(0, 0.05, 3),
                   rng.normal(0, 0.1, 3))
    w0, w1, a0, a1 = rng.normal(0, 1, 3), rng.normal(0, 1, 3), rng.normal([0, 0, 9.8], 2), rng.normal([0, 0, 9.8], 2)

    def run(dx):
        x = vio.State(exp_so3(dx[:3]) @ x0.R, x0.p + dx[3:6], x0.v + dx[6:9], x0.bg + dx[9:12], x0.ba + dx[12:15])
        f = vio.Filter(x, np.eye(15), record=True)
        f.propagate_interval(w0, a0, w1, a1, 0.005)
        return f
    f0, eps, J = run(np.zeros(15)), 1e-6, np.zeros((15, 15))
    for i in range(15):
        e = np.eye(15)[i] * eps
        fp, fm = run(e), run(-e)
        J[:, i] = np.r_[log_so3(fp.R @ fm.R.T), fp.p - fm.p, fp.v - fm.v, fp.bg - fm.bg, fp.ba - fm.ba] / (2 * eps)
    assert np.abs(J - f0.Phi[-1]).max() < 1e-6


def _off_grid(offset):
    """A noise-free 400 Hz log of the simulator's analytic trajectory, and frame stamps `offset` s off its samples."""
    sim = vio.simulate(2.0, imu_hz=400.0, noise=None, sigma_px=0.0, walk=False, n_landmarks=10)
    x = vio.sim_state(sim, 0)
    return (sim.t, sim.gyro, sim.acc), sim.t[40] + offset + 0.1 * np.arange(15), x.bg, x.ba             # constant biases


def _truth(t, bg, ba):
    p, v, _, R, _ = vio.trajectory(np.array([t]))
    return vio.State(R[0], p[0], v[0], bg, ba)


@pytest.mark.parametrize("offset", [0.0, 1e-5, 0.0004, 0.00125, 0.0021, 0.00249])
def test_imu_factor_covers_the_whole_interval_between_stamps_off_the_sample_grid(offset):
    """Until 2026-12-23 only the samples between the stamps counted: off the grid, each interval lost one sample period
    (5 ms of 100 at 200 Hz). EuRoC's images fall on IMU samples, which hid it. Oracle: the analytic trajectory."""
    imu, ts, *b0 = _off_grid(offset)
    for a, b in zip(ts[:-1], ts[1:]):
        xi, xj = _truth(a, *b0), _truth(b, *b0)
        pim = vio.imu_between(*imu, a, b, xi.bg, xi.ba, vio.Noise())
        assert abs(pim.dt - (b - a)) < 1e-9
        r = pre.residual(xi.R, xi.v, xi.p, xj.R, xj.v, xj.p, pim, xi.bg, xi.ba)
        assert np.abs(r).max() < 2e-5, r


def test_imu_steps_reach_the_frame_stamp_off_the_sample_grid():
    """The filters' propagation: at every stamp the state is the trajectory's at that stamp, not at the last sample."""
    imu, ts, *b0 = _off_grid(0.0011)
    x = _truth(ts[0], *b0)
    f = vio.Filter(x, np.eye(15) * 1e-6, vio.Noise())
    for a, b in zip(ts[:-1], ts[1:]):
        for s in vio.imu_steps(*imu, a, b):
            f.propagate_interval(*s)
    x = _truth(ts[-1], *b0)
    assert np.linalg.norm(log_so3(f.R.T @ x.R)) < 5e-5 and np.abs(f.p - x.p).max() < 1e-4 and np.abs(f.v - x.v).max() < 1e-4


def test_imu_steps_on_the_grid_are_the_samples_and_a_gap_is_bridged():
    t = np.arange(21) * 0.005
    g, a = np.c_[t, 2 * t, 0 * t], np.c_[1 + t, 0 * t, 0 * t]
    s = list(vio.imu_steps(t, g, a, t[3], t[7]))
    assert len(s) == 4 and all(np.array_equal(s[k][0], g[3 + k]) and s[k][4] == t[4 + k] - t[3 + k] for k in range(4))
    keep = np.r_[0:8, 12:21]                                                       # four samples lost inside the interval
    pim = vio.imu_between(t[keep], g[keep], a[keep], t[2], t[18], np.zeros(3), np.zeros(3), vio.Noise())
    assert abs(pim.dt - (t[18] - t[2])) < 1e-9
    with pytest.raises(ValueError):                                                # no IMU data for most of the interval
        vio.imu_between(t, g, a, 0.09, 0.19, np.zeros(3), np.zeros(3), vio.Noise())


def test_window_covariance_is_the_full_inverse_and_takes_a_lone_mono_point():
    """Against the inverse of the whole system, landmarks included. A point one camera saw once has a singular 3 x 3 block and
    says nothing about the state: the covariance with it equals the one without."""
    sim = vio.simulate(0.4, seed=4)
    def window(extra):
        w = vio.Window(sim.cam, n_win=10)
        for i, (k, ids, z) in enumerate(sim.frames):
            pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[k], w.X[-1].bg, w.X[-1].ba, w.noise)
            w.add(sim.t[k], ids, z, pim, vio.sim_state(sim, k))
            if i == 0:
                w.set_prior([1e-3] * 6 + [1e-2] * 3 + [1e-3] * 3 + [1e-2] * 3)
        if extra:
            keys, z = w.obs[-1]
            w.L[10**6] = w.X[-1].p + w.X[-1].R @ sim.cam.T_BC[:3, :3] @ np.array([0.3, 0.2, 4.0])
            w.obs[-1] = np.r_[keys, 10**6], np.r_[z, [[400.0, 260.0, np.nan]]]
        return w
    w = window(False)
    Hcc, _, Hll, _, Hcl, _, _ = w._system(at=w._first())            # with first estimates, the default, the window is linearised there
    n, H = len(Hcc), np.zeros((len(Hcc) + 3 * len(Hll),) * 2)
    H[:n, :n], H[:n, n:], H[n:, :n] = Hcc, Hcl, Hcl.T
    for i, h in enumerate(Hll):
        H[n + 3 * i:n + 3 * i + 3, n + 3 * i:n + 3 * i + 3] = h
    full = np.linalg.inv(H)
    for k in (0, -1):
        i = np.arange(n)[:15] if k == 0 else np.arange(n)[-15:]
        assert np.abs(w.covariance(k) - full[np.ix_(i, i)]).max() < 1e-6 * np.abs(full[np.ix_(i, i)]).max()
    assert np.abs(window(True).covariance() - w.covariance()).max() < 1e-9 * np.abs(w.covariance()).max()


@pytest.mark.parametrize("m", [2, 11])
@pytest.mark.parametrize("start", [0.3, 0.5, 2.0, 3.0, 6.0])
def test_triangulate_from_a_poor_first_depth(m, start):
    """Pixels without noise, so the answer is the landmark. Full Gauss-Newton steps miss it from twice the depth on."""
    cam, X = vio.default_cam(), np.array([6.0, 0.5, -0.4])
    p, R = np.c_[np.zeros(m), np.linspace(0, 0.4, m), np.zeros(m)], np.tile(np.eye(3), (m, 1, 1))
    z = np.array([vio.project(cam, Ri, pi, X[None])[0][0] for Ri, pi in zip(R, p)])
    for run in (contextlib.nullcontext, _native.off):
        with run():
            assert np.abs(vio.triangulate(cam, R, p, z, p[0] + start * (X - p[0])) - X).max() < 1e-7


@pytest.mark.parametrize("gain", [1.0, 0.9, 0.5])
def test_stereo_match_of_a_darker_right_image(gain):
    """The left image moved by 20.3 px and darkened: with equal_exposure=False the known disparity comes back at any gain."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    L = cv2.GaussianBlur(rng.uniform(0, 255, (480, 752)).astype(np.float32), (0, 0), 4)
    L = cv2.normalize(L, None, 20, 230, cv2.NORM_MINMAX)
    R = cv2.warpAffine(L, np.float32([[1, 0, -20.3], [0, 1, 0]]), (752, 480), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    L, R = (np.round(np.clip(I + rng.normal(0, 1, L.shape), 0, 255)).astype(np.uint8) for I in (L, R * gain))

    def good(**kw):
        z = vio.klt_tracks([(0.0, L, R)], 0.0, **kw)[0][2]
        return np.mean(np.abs(z[:, 0] - z[:, 2] - 20.3) < 0.1)                # a failed match is NaN and counts as wrong
    assert good(equal_exposure=False) > 0.9
    ones = [vio.klt_tracks([(0.0, L, R)], 0.0, equal_exposure=e)[0][2] for e in (None, gain == 1.0)]
    np.testing.assert_array_equal(*ones)                                  # None: as it is where the two are alike, else corrected
    if gain == 0.5:
        with pytest.warns(RuntimeWarning, match="stereo match"):
            assert good() < 0.5


@pytest.mark.filterwarnings("ignore:only 0% of the tracks")            # left and right are the same image here: no disparity
def test_tracking_through_a_jump_of_the_exposure():
    """The second frame is moved by (3.4, 0) px and 0.6 times as bright: the tracks go through it only with equal_exposure=False."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(4)
    L = cv2.normalize(cv2.GaussianBlur(rng.uniform(0, 255, (480, 752)).astype(np.float32), (0, 0), 4), None, 20, 230, cv2.NORM_MINMAX)
    L1 = 0.6 * cv2.warpAffine(L, np.float32([[1, 0, 3.4], [0, 1, 0]]), (752, 480), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    L, L1 = (np.round(np.clip(I + rng.normal(0, 1, I.shape), 0, 255)).astype(np.uint8) for I in (L, L1))

    def good(**kw):
        (_, i0, z0), (_, i1, z1) = vio.klt_tracks([(0.0, L, L), (0.1, L1, L1)], 0.0, every=1, **kw)
        _, a, b = np.intersect1d(i0, i1, return_indices=True)
        return np.sum(np.linalg.norm(z1[b, :2] - z0[a, :2] - [3.4, 0], axis=1) < 0.1) / len(i0)
    assert good(equal_exposure=False) > 0.9 and good() < 0.5
    assert good(equal_exposure=None) == good(equal_exposure=False)


@pytest.mark.parametrize("gain, offset, corrected", [(1.0, 0, False), (1.04, 0, False), (1.07, 0, True), (1.0, 4, False), (1.0, 8, True)])
def test_a_pair_is_corrected_from_five_percent_on(gain, offset, corrected):
    """An image of mean 100 and spread 30, the other with another gain and offset: only a mean or a spread more than 5 % off counts."""
    pytest.importorskip("cv2")
    from slamfoundry.estimation import _vio_tracker
    x = np.tile(np.array([70, 130], np.uint8), (480, 376))
    y = np.round(x * gain + offset).astype(np.uint8)
    assert _vio_tracker._differ(x, y) is _vio_tracker._differ(y, x) is corrected


@pytest.mark.parametrize("native", ["0", "1"])
def test_one_landmark_that_overshoots_does_not_stop_the_window(monkeypatch, native):
    """A landmark 4 times too far away needs a damped step. With the damping on the states alone no try succeeded and every
    other landmark kept its error too."""
    monkeypatch.setattr(vio._native, "_on", native == "1")             # the environment is read once, at import
    sim = vio.simulate(1.0, seed=3)

    def solved(spoil):
        w = vio.Window(sim.cam, huber=1e9, iters=30)
        for i, (k, ids, z) in enumerate(sim.frames[:5]):
            pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[k], w.X[-1].bg, w.X[-1].ba, vio.Noise())
            w.add(sim.t[k], ids, z, pim, vio.sim_state(sim, 0) if i == 0 else None)
            if i == 0:
                w.set_prior([1e-3] * 6 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)
        if spoil:
            for kk in w.L:
                w.L[kk] = w.L[kk] + 0.02
            kk = min(w.L)
            w.L[kk] = w.X[0].p + 4 * (w.L[kk] - w.X[0].p)
            w.optimize()
        return w._cost()
    assert abs(solved(True) - solved(False)) < 1e-3


@pytest.mark.parametrize("native", ["1", "0"])
def test_a_landmark_too_close_to_see_does_not_freeze_the_window(monkeypatch, native):
    """An observation nearer than 0.1 m costs the same constant before and after a step. While only the trial cost held
    it, every step looked 1499 worse than the start and was refused."""
    monkeypatch.setattr(vio._native, "_on", native == "1")             # the environment is read once, at import
    sim = vio.simulate(1.0, seed=3)
    w = vio.Window(sim.cam, huber=3.0, iters=30)
    for i, (k, ids, z) in enumerate(sim.frames[:5]):
        pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[k], w.X[-1].bg, w.X[-1].ba, vio.Noise())
        w.add(sim.t[k], ids, z, pim, vio.sim_state(sim, 0) if i == 0 else None)
        if i == 0:
            w.set_prior([1e-3] * 6 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)
    kk = next(k for k in w.obs[-1][0] if k in w.L)
    w.L[kk] = w.X[-1].p + 0.01 * (w.L[kk] - w.X[-1].p)                    # a few centimetres in front of the newest camera
    assert abs(w._reduced()[2] - w._cost()) < 1e-6 * w._cost()
    good = w.X[-1].p.copy()
    w.X[-1] = w.X[-1]._replace(p=good + 0.05)
    w.optimize()
    assert np.linalg.norm(w.X[-1].p - good) < 0.01


def test_msckf_warns_when_its_gate_refuses_most_tracks():
    """Start velocity 3 m/s wrong with a prior of 0.05 m/s: the gate refuses nearly every track and the filter runs on the
    IMU alone. With the right start it passes about chi2_p of them and says nothing."""
    sim = vio.simulate(6.0, seed=0)
    fr, x0 = [(sim.t[k], ids, z) for k, ids, z in sim.frames], vio.sim_state(sim, 0)
    P0 = np.diag(np.r_[[1e-3] * 6, [0.05] * 3, [5e-3] * 3, [0.05] * 3] ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = vio.run_msckf(fr, sim.cam, x0, P0, (sim.t, sim.gyro, sim.acc))[3]
    offered, used = np.sum(f.gate, 0)
    assert len(f.gate) == len(fr) and offered > 100 and used / offered > 0.85
    with pytest.warns(RuntimeWarning, match="gate"):
        vio.run_msckf(fr, sim.cam, x0._replace(v=x0.v + [3.0, 0, 0]), P0, (sim.t, sim.gyro, sim.acc))


@pytest.mark.parametrize("wrong, hint", [("degrees", "rad/s"), ("in g", "m/s"), ("swapped", "m/s"), ("millimetres", "baseline"),
                                         ("cameras swapped", "to the right")])
def test_input_in_the_wrong_unit_is_said_aloud(wrong, hint):
    """The right input passes without a word; each wrong one gives a warning that names the unit expected. The simulated
    flight turns gently, so degrees are tried on a turn five times as fast: below 35 deg/s nothing can be said."""
    sim = vio.simulate(3.0, seed=0)
    fr, imu, cam = [(sim.t[k], ids, z) for k, ids, z in sim.frames], (sim.t, sim.gyro, sim.acc), sim.cam
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vio.check_input(fr, cam, imu)
    if wrong == "millimetres":
        cam = cam._replace(b=1000 * cam.b)
    elif wrong == "cameras swapped":
        cam = cam._replace(b=-cam.b)
    else:
        imu = {"degrees": (sim.t, np.degrees(5 * sim.gyro), sim.acc), "in g": (sim.t, sim.gyro, sim.acc / 9.81),
               "swapped": (sim.t, sim.acc, sim.gyro)}[wrong]
    with pytest.warns(RuntimeWarning, match=hint):
        vio.check_input(fr, cam, imu)


def test_stamps_in_two_units_are_refused():
    sim = vio.simulate(1.0, seed=0)
    fr = [(sim.t[k], ids, z) for k, ids, z in sim.frames]
    with pytest.raises(ValueError, match="same unit"):
        vio.run_window(fr, sim.cam, vio.sim_state(sim, 0), imu=(1e9 * sim.t, sim.gyro, sim.acc))


@pytest.mark.parametrize("unit", [1e3, 1e6, 1e9])
@pytest.mark.parametrize("run", ["window", "msckf", "loose"])
def test_both_logs_in_milliseconds_or_smaller_are_refused(run, unit):
    """EuRoC writes both logs in nanoseconds, so the two agree and only the size of the gap is wrong."""
    sim = vio.simulate(1.0, seed=0)
    fr, x0 = [(unit * sim.t[k], ids, z) for k, ids, z in sim.frames], vio.sim_state(sim, 0)
    imu, P0 = (unit * sim.t, sim.gyro, sim.acc), 1e-4 * np.eye(15)
    with pytest.raises(ValueError, match="seconds"):
        if run == "window":
            vio.run_window(fr, sim.cam, x0, imu=imu)
        elif run == "msckf":
            vio.run_msckf(fr, sim.cam, x0, P0, imu)
        else:
            vio.run_loose([(f[0], x0.R, x0.p) for f in fr], x0, P0, imu)


def test_a_nan_in_the_imu_log_is_refused():
    sim = vio.simulate(1.0, seed=0)
    gyro = sim.gyro.copy(); gyro[7, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        vio.check_input([(sim.t[k], ids, z) for k, ids, z in sim.frames], sim.cam, (sim.t, gyro, sim.acc))


def test_msckf_says_when_it_never_used_a_track():
    """No stereo match at all, as with the two images swapped: nothing reaches the gate, so its share says nothing."""
    sim = vio.simulate(3.0, seed=0)
    fr = [(sim.t[k], ids, np.c_[z[:, :2], np.full(len(z), np.nan)]) for k, ids, z in sim.frames]
    with pytest.warns(RuntimeWarning, match="no track"):
        vio.run_msckf(fr, sim.cam, vio.sim_state(sim, 0), 1e-4 * np.eye(15), (sim.t, sim.gyro, sim.acc))


def test_loose_coupling_returns_the_covariance_of_every_pose():
    """At the first pose nothing has been propagated: each of the six coordinates has the variance of two independent
    readings of it, 1 / (1 / prior + 1 / measured). Later poses keep it below the measured variance."""
    sim = vio.simulate(2.0, seed=0)
    x0, prior = vio.sim_state(sim, 0), 4e-4
    poses = [(sim.t[k], x0.R, x0.p) for k, *_ in sim.frames]
    out = vio.run_loose(poses, x0, prior * np.eye(15), (sim.t, sim.gyro, sim.acc), sig_th=0.01, sig_p=0.02, cov=True)
    t, xs, P = out
    assert len(vio.run_loose(poses, x0, prior * np.eye(15), (sim.t, sim.gyro, sim.acc))) == 2 and P.shape == (len(t), 6, 6)
    want = [1 / (1 / prior + 1 / 0.01**2)] * 3 + [1 / (1 / prior + 1 / 0.02**2)] * 3
    assert np.allclose(np.diag(P[0]), want, rtol=1e-9)
    assert np.all(np.diagonal(P, axis1=1, axis2=2) < np.array([0.01**2] * 3 + [0.02**2] * 3))


@pytest.mark.parametrize("clones", [0, 2])
def test_a_position_fix_is_the_scalar_kalman_update(clones):
    """Position known to 0.2 m and uncorrelated with the rest, one fix with 0.2, 0.1 and 0.4 m: the gain per axis is 0.04 / (0.04 + s^2)
    = 1/2, 4/5 and 1/5, by hand. Clones taken before the fix share the error of the position, so they move with it."""
    P0 = np.diag(np.repeat([0.01, 0.04, 0.09, 1e-4, 1e-2], 3))
    f = vio.Filter(vio.State(exp_so3([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0]), np.ones(3), np.zeros(3), np.zeros(3)), P0)
    for k in range(clones):
        f.clone(k)
    R = f.R.copy()
    f.update_position(np.array([2.0, 3.0, 4.0]), [0.2, 0.1, 0.4])
    assert np.allclose(f.p, [1.5, 2.8, 3.2], atol=1e-14) and np.allclose(np.diag(f.P)[3:6], [0.02, 0.008, 0.032], atol=1e-15)
    assert np.array_equal(f.R, R) and np.array_equal(f.v, np.ones(3))
    assert all(np.allclose(c[1], f.p, atol=1e-14) for c in f.clones)


def test_a_position_fix_away_from_the_body_origin():
    """The rows of H against the filter's own correction, and by hand: the prior knows all but the yaw, the arm points along x, so an antenna 0.1 m to the
    left of where it was expected 2 m ahead means a yaw of atan(0.1 / 2)."""
    x = vio.State(exp_so3([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0]), np.ones(3), np.zeros(3), np.zeros(3))
    arm, seen = np.array([0.5, -0.8, 1.2]), []
    f = vio.Filter(x, 1e-2 * np.eye(15))
    f._update = lambda H, r, Rn: seen.append((H, r))
    f.update_position(np.zeros(3), 1.0, arm)
    H, r = seen[0]
    for k in range(15):
        g = vio.Filter(x, 1e-2 * np.eye(15))
        g._correct(1e-6 * np.eye(15)[k])
        assert np.allclose((g.p + g.R @ arm - f.p - f.R @ arm) / 1e-6, H[:, k], atol=2e-6)
    assert np.allclose(r, -(f.p + f.R @ arm))
    P = np.diag(np.r_[1e-12, 1e-12, 1.0, np.full(12, 1e-12)])
    f = vio.Filter(vio.State(np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)), P)
    for _ in range(5):
        f.update_position(np.array([2 * np.cos(0.05), 2 * np.sin(0.05), 0.0]), 1e-3, [2.0, 0.0, 0.0])
    assert np.allclose(log_so3(f.R), [0, 0, 0.05], atol=1e-5) and np.allclose(f.p, 0, atol=1e-6)


def test_a_name_replaced_in_vio_is_replaced_where_it_is_used(monkeypatch):
    """vio is written in several files. Tests, tools and chapters replace these names to compare one version with another."""
    sim = vio.simulate(2.0, seed=1)
    frames = [(k * sim.dt, i, z) for k, i, z in sim.frames]
    imu, x0, seen = (sim.t, sim.gyro, sim.acc), vio.sim_state(sim, 0), set()
    names = "imu_between", "_imu_jac", "triangulate", "nullspace_project"
    old = {n: getattr(vio, n) for n in names}

    def run():
        vio.run_window(frames, sim.cam, x0, imu=imu, fej=False)      # fej=False: the window that calls _imu_jac
        vio.run_msckf(frames, sim.cam, x0, 1e-4 * np.eye(15), imu)
    with _native.off():                                           # the kernels call none of the four
        with monkeypatch.context() as m:
            for name in names:
                m.setattr(vio, name, lambda *a, _n=name, **k: seen.add(_n) or old[_n](*a, **k))
            run()
        assert seen == set(names)
        seen.clear()
        run()
    assert not seen and all(getattr(vio, n) is old[n] for n in names)
    for part in (vio._vio_sim, vio._vio_start, vio._vio_imu, vio._vio_window, vio._vio_filter, vio._vio_tracker, vio._vio_live):
        for name, value in vars(part).items():
            assert name.startswith("__") or getattr(vio, name, value) is value, (part.__name__, name)
