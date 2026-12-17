"""Tests of slamkit.vio against independent answers: finite differences, slamkit.lie and slamkit.preint, hand
calculations, and the exact truth of the simulator."""
import numpy as np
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
    pim = pre.preintegrate(np.zeros((100, 3)), np.tile([2.0, 0.0, 9.81], (100, 1)), 0.005, np.zeros(3), np.zeros(3))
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
