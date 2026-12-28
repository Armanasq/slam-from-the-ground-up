"""slamfoundry.dynamic against answers that do not come from its own code: the chi-square tail in closed form, OpenCV's
projectPoints, finite differences, a Monte Carlo of the static hypothesis, the epipolar constraint, TUM's own
associate.py, a hand-written quaternion and hand-built occupancy maps."""
import importlib.util
import os
from pathlib import Path
import numpy as np
import cv2
import pytest
from slamfoundry import dynamic as dy, maps, vo
from slamfoundry.pose import make_T, rotvec_to_R

K = dy.K_FR3


def test_chi2_threshold_closed_form():
    # two degrees of freedom: P(x > c) = exp(-c / 2), so c = -2 ln(alpha); one: c = 1.959964^2 at 0.05
    assert dy.chi2_threshold(0.01, 2) == pytest.approx(-2 * np.log(0.01), abs=1e-9)
    assert dy.chi2_threshold(0.05, 2) == pytest.approx(5.991465, abs=1e-6)
    assert dy.chi2_threshold(0.05, 1) == pytest.approx(1.959964 ** 2, abs=1e-5)


def scene(rng, n=200):
    X0 = np.c_[rng.uniform(-1.5, 1.5, n), rng.uniform(-1, 1, n), rng.uniform(1.0, 3.5, n)]   # frame 0 camera frame
    T10 = make_T(rotvec_to_R([0.01, -0.02, 0.015]), np.array([0.05, -0.01, 0.02]))
    return X0, T10


def cv_project(X, T=np.eye(4)):
    rv, _ = cv2.Rodrigues(T[:3, :3])
    return cv2.projectPoints(X, rv, T[:3, 3], K, None)[0][:, 0]


def test_residual_zero_for_static_and_equal_to_projection_shift_for_moving():
    rng = np.random.default_rng(0)
    X0, T10 = scene(rng)
    u0, u1 = cv_project(X0), cv_project(X0, T10)
    r, _ = dy.mc_residual(u0, X0[:, 2], u1, T10, K)
    assert np.abs(r).max() < 1e-6
    dX = np.array([0.04, 0.0, 0.0])                                          # the point moves 4 cm along x of frame 0
    u1m = cv_project(X0 + dX, T10)
    r, _ = dy.mc_residual(u0, X0[:, 2], u1m, T10, K)
    assert np.allclose(r, u1m - u1, atol=1e-6)


def test_depth_jacobian_by_finite_difference():
    rng = np.random.default_rng(1)
    X0, T10 = scene(rng, 50)
    u0 = cv_project(X0)
    z, h = X0[:, 2], 1e-6
    _, j = dy.mc_residual(u0, z, u0, T10, K)
    rp, _ = dy.mc_residual(u0, z + h, u0, T10, K)
    rm, _ = dy.mc_residual(u0, z - h, u0, T10, K)
    assert np.allclose(j, -(rp - rm) / (2 * h), atol=1e-4)                  # r = u1 - pred, so d r / d z = -j


def test_false_flag_rate_equals_alpha_under_the_static_hypothesis():
    # draw pixel and depth noise from the model the test assumes; the share flagged must be alpha
    rng = np.random.default_rng(2)
    X0, T10 = scene(rng, 4000)
    s0, s1 = 1.2 ** rng.integers(0, 4, len(X0)), 1.2 ** rng.integers(0, 4, len(X0))
    z_meas = X0[:, 2] + rng.normal(0, 1, len(X0)) * dy.DEPTH_C * X0[:, 2] ** 2
    u0 = cv_project(X0) + rng.normal(0, 1, (len(X0), 2)) * s0[:, None]
    u1 = cv_project(X0, T10) + rng.normal(0, 1, (len(X0), 2)) * s1[:, None]
    rates = []
    for a in (0.05, 0.01):
        d2, ok = dy.mc_test(u0, z_meas, s0, u1, s1, T10, K, a)
        rates.append(1 - ok.mean())
    # the depth term is linearised, so allow the binomial spread (3 sigma) plus a little
    assert abs(rates[0] - 0.05) < 3 * np.sqrt(0.05 * 0.95 / 4000) + 0.005
    assert abs(rates[1] - 0.01) < 3 * np.sqrt(0.01 * 0.99 / 4000) + 0.003


def test_epipolar_test_blind_along_the_line_reprojection_test_not():
    rng = np.random.default_rng(3)
    X0, T10 = scene(rng, 100)
    u0, u1 = cv_project(X0), cv_project(X0, T10)
    one = np.ones(len(u0))
    d2, ok = dy.epipolar_test(u0, one, u1, one, T10, K)
    assert d2.max() < 1e-10 and ok.all()
    # move each point 10 cm parallel to the baseline: it stays in its epipolar plane, so its image in frame 1 slides
    # along the epipolar line. (Moving along the viewing ray of frame 0 also keeps it there, but that motion looks
    # like a depth error and the reprojection test cannot tell it either.)
    c1 = -T10[:3, :3].T @ T10[:3, 3]
    u1r = cv_project(X0 + 0.10 * c1 / np.linalg.norm(c1), T10)
    d2e, oke = dy.epipolar_test(u0, one, u1r, one, T10, K)
    d2r, okr = dy.mc_test(u0, X0[:, 2], one, u1r, one, T10, K)
    assert d2e.max() < 1e-8 and oke.all()
    assert (~okr).mean() > 0.5


def test_quaternion_order_scalar_last():
    # 90 deg about z, TUM order qx qy qz qw: x maps to y
    T = dy.tum_poses([[1, 2, 3, 0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]])[0]
    assert np.allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(T[:3, 3], [1, 2, 3])


TOOLS = Path(os.environ.get("SLAM_EXTRA", "/nonexistent")) / "tum" / "tools" / "py3" / "associate.py"


@pytest.mark.skipif(not TOOLS.exists(), reason="TUM tools not fetched")
def test_associate_matches_tum_script():
    spec = importlib.util.spec_from_file_location("tum_associate", TOOLS)
    tum = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tum)
    rng = np.random.default_rng(4)
    t1 = np.cumsum(rng.uniform(0.025, 0.045, 400))
    t2 = np.cumsum(rng.uniform(0.025, 0.045, 380)) + 0.004                  # a second clock, drifting against t1
    for dt in (0.02, 0.01):
        i, j = dy.tum_associate(t1, t2, dt)
        ref = tum.associate({a: [] for a in t1}, {b: [] for b in t2}, 0.0, dt)
        assert [(t1[a], t2[b]) for a, b in zip(i, j)] == sorted(ref)


def test_depth_at_range_and_missing():
    d = np.zeros((480, 640), np.float32)
    d[10, 20], d[10, 21], d[10, 22] = 2.0, 5.0, 0.05
    z = dy.depth_at(d, np.array([[20.2, 9.8], [21.0, 10.0], [22.0, 10.0], [30.0, 10.0]]))
    assert z[0] == 2.0 and np.isnan(z[1:]).all()


def test_difference_states_by_hand():
    v = 1.0
    A, B = maps.OccupancyMap(v), maps.OccupancyMap(v)
    k = maps.pack(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]]))
    # A: 0 occupied, 1 occupied, 2 free, 3 occupied; B: 0 occupied, 1 free, 2 occupied, 4 occupied; 3 unseen by B
    A.integrate(k[[0, 1, 3]], k[[2]])
    B.integrate(k[[0, 2, 4]], k[[1]])
    D = dy.difference(A, B)
    assert list(D["persistent"]) == [k[0]] and list(D["disappeared"]) == [k[1]]
    assert list(D["appeared"]) == [k[2]] and list(D["unconfirmed_A"]) == [k[3]] and list(D["unconfirmed_B"]) == [k[4]]


def test_difference_needs_three_beams_for_absence():
    v = 1.0
    A, B = maps.OccupancyMap(v), maps.OccupancyMap(v)
    k = maps.pack(np.array([[0, 0, 0], [1, 0, 0]]))
    A.integrate(k, k[:0])                                  # both occupied in A
    B.integrate(k[:0], k[[0]])                             # B crosses voxel 0 once ...
    for _ in range(3):
        B.integrate(k[:0], k[[1]])                         # ... and voxel 1 three times: l = -1.2
    D = dy.difference(A, B, l_free=-1.2)
    assert list(D["disappeared"]) == [k[1]] and list(D["unconfirmed_A"]) == [k[0]]
    D = dy.difference(A, B)
    assert sorted(D["disappeared"]) == sorted(k)


def test_matches_equal_those_with_a_mask_of_all_pairs():
    rng = np.random.default_rng(9)
    p0 = rng.uniform(0, [640, 480], (400, 2)).round()
    d0 = rng.integers(0, 256, (400, 32), dtype=np.uint8)
    k = rng.permutation(400)[:300]
    p1, d1 = p0[k] + rng.normal(0, 30, (300, 2)).round(), d0[k] ^ (rng.integers(0, 256, (300, 32)) & rng.integers(0, 256, (300, 32)) & 73).astype(np.uint8)
    p1[0], d1[0] = p0[k[0]] + [36, 48], d0[k[0]]                             # exactly 60 pixels away: outside
    i0, i1 = dy.match_frames(p0, d0, p1, d1)
    j1, j0 = vo.match(d1, d0, (np.hypot(*(p1[:, None] - p0[None]).transpose(2, 0, 1)) < 60).astype(np.uint8))
    assert np.array_equal(i0, j0) and np.array_equal(i1, j1) and 0 not in i1
    assert 100 < len(i0) < 300 and (k[i1] == i0).mean() > 0.9
