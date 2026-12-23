"""Tests of slamkit.vio against independent answers: finite differences, slamkit.lie and slamkit.preint, hand
calculations, and the exact truth of the simulator."""
import numpy as np
import pytest
from scipy.linalg import subspace_angles
from slamkit import vio, preint as pre
from slamkit.lie import exp_so3, log_so3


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
    """The simulator, slamkit.preint (via imu_between) and the filter's propagation share one hold, so with noise-free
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
