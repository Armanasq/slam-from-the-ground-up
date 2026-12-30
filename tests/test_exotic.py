"""Chapter 27 checks. Known answers: hand calculations, the geometry of a rotating sensor, and Monte Carlo."""
import numpy as np
import pytest
from slamfoundry import exotic as ex
from slamfoundry.pose import hat

rng = np.random.default_rng(27)


def test_doppler_ls_hand_case():
    # rays along x, y, z: each radial velocity is minus one velocity component
    u = np.eye(3)
    v = np.array([10.0, -1.0, 0.5])
    assert np.allclose(ex.doppler_ls(u, np.array([-10.0, 1.0, -0.5])), v, atol=1e-12)


def test_rotation_never_reaches_the_doppler():
    # a static point p seen from a sensor with velocity v and angular rate w moves at -(v + w x p) in the sensor
    # frame; w x p is perpendicular to p, so the radial component is -u.v whatever w is
    P = rng.normal(size=(50, 3)) * 10
    v, w = np.array([8.0, 0.3, -0.1]), np.array([0.1, -0.2, 0.9])
    u = P / np.linalg.norm(P, axis=1, keepdims=True)
    vr = np.einsum("ij,ij->i", u, -(v + P @ hat(w).T))
    assert np.allclose(ex.doppler_ls(u, vr), v, atol=1e-10)


def test_yaw_rate_needs_a_forward_lever_arm():
    # planar sensor velocity with zero lateral velocity at the rotation centre: v_s = (v - w r_y, w r_x)
    for r, observable in [((0.0, 0.0), False), ((0.0, 0.8), False), ((1.2, 0.0), True), ((1.2, -0.5), True)]:
        J = np.array([[1.0, -r[1]], [0.0, r[0]]])          # d v_s / d (v, w)
        assert (np.linalg.matrix_rank(J) == 2) == observable


def test_ransac_rejects_movers():
    az, el = rng.uniform(-0.7, 0.7, 300), rng.uniform(-0.25, 0.25, 300)
    u = ex.unit_rays(az, el)
    v = np.array([12.0, 0.4, 0.1])
    vr = -u @ v
    movers = np.arange(300) < 90
    vr[movers] += rng.uniform(2.0, 8.0, movers.sum())
    vh, inl = ex.doppler_ransac(u, vr, thresh=0.5, rng=np.random.default_rng(1))
    assert np.allclose(vh, v, atol=1e-9) and not inl[movers].any() and inl[~movers].all()
    assert np.linalg.norm(ex.doppler_ls(u, vr) - v) > 1.0     # plain least squares is pulled away


def test_doppler_cov_matches_monte_carlo():
    cfg = dict(ex.RADAR, sig_az=np.radians(1.0), sig_el=np.radians(1.0))
    az, el = rng.uniform(-0.7, 0.7, 200), rng.uniform(-0.25, 0.25, 200)
    v = np.array([12.0, -1.0, 0.2])
    vr0 = -ex.unit_rays(az, el) @ v
    est = []
    for _ in range(3000):
        u = ex.unit_rays(az + rng.normal(0, cfg["sig_az"], 200), el + rng.normal(0, cfg["sig_el"], 200))
        est.append(ex.doppler_ls(u, vr0 + rng.normal(0, cfg["sig_vr"], 200)))
    emp = np.cov(np.array(est).T)
    pred = ex.doppler_cov(az, el, v, cfg)
    assert np.allclose(np.sqrt(np.diag(emp)), np.sqrt(np.diag(pred)), rtol=0.1)


def test_events_hand_case():
    # log intensity rises by 0.55 in the first interval, then falls to 0.05 above the start; C = 0.2
    I = 100.0 * np.exp(np.array([0.0, 0.55, 0.05])).reshape(3, 1, 1)
    x, y, t, p, Lref = ex.events_from_frames(np.log(I), np.array([0.0, 1.0, 2.0]), 0.2)
    assert list(p) == [1, 1, -1]
    assert np.allclose(t, [0.2 / 0.55, 0.4 / 0.55, 1.0 + 0.35 / 0.5])
    assert np.isclose(Lref[0, 0], np.log(100.0) + 0.2)


def test_events_fire_on_an_exact_tie():
    # 81 -> 36 -> 81: the return trip is an exact multiple of C away from the reference, so all 4 events must fire
    # in that interval, not one frame late (found by chapter 27 check E2, see ledger.md)
    L = np.log(np.array([81.0, 36.0, 81.0, 81.0])).reshape(4, 1, 1)
    x, y, t, p, Lref = ex.events_from_frames(L, np.arange(4.0), 0.2)
    assert list(p) == [-1] * 4 + [1] * 4 and np.all(np.isfinite(t)) and t.max() <= 2.0
    assert abs(Lref[0, 0] - np.log(81.0)) < 1e-9


def test_events_keep_the_reference_within_c():
    L = np.cumsum(rng.normal(0, 0.3, (20, 8, 9)), axis=0)
    C = 0.15
    x, y, t, p, Lref = ex.events_from_frames(L, np.arange(20.0), C)
    assert np.all(np.abs(L[-1] - Lref) < C)
    S = np.zeros((8, 9))
    np.add.at(S, (y, x), p)
    assert np.allclose(L[0] + C * S, Lref)
    assert np.all(np.diff(t[np.argsort(t)]) >= 0) and t.min() > 0 and t.max() <= 19


def test_lin_log_is_continuous_at_the_knee():
    a, b, c = ex.lin_log([19.999999, 20.0, 20.000001])
    assert abs(a - b) < 1e-6 and abs(c - b) < 1e-6


def test_ransac_draws_more_samples_when_few_returns_are_static():
    """30 % static of 100: 100 samples of three miss an all-static one with probability (1 - 0.3^3)^100 = 6.5 %, and
    21 of 200 scans came out wrong. Enough samples for the consensus found leave at most 1 in 200."""
    wrong = 0
    for s in range(200):
        r = np.random.default_rng(s)
        u = ex.unit_rays(r.uniform(-1, 1, 100), r.uniform(-0.3, 0.3, 100))
        vr = -u @ [10.0, 0, 0] + r.normal(0, 0.1, 100)
        clutter = r.random(100) > 0.3
        vr[clutter] = r.uniform(-15, 15, clutter.sum())
        wrong += np.linalg.norm(ex.doppler_ransac(u, vr, rng=r)[0] - [10.0, 0, 0]) > 1
    assert wrong <= 1, wrong


def test_ransac_refuses_what_chance_would_give():
    """Radial velocities of nothing static, uniform or bunched about 0: no velocity, where one came back before. A sensor that stands still among a few
    ghosts, and one that stands still with half of the returns on a mover, still answer."""
    for s in range(60):
        r = np.random.default_rng(s)
        n = (12, 50, 200)[s % 3]
        u = ex.unit_rays(r.uniform(-0.7, 0.7, n), r.uniform(-0.26, 0.26, n))
        vr = r.uniform(-15, 15, n) if s % 2 else r.normal(0, 5, n)
        with pytest.raises(ValueError, match="no velocity"):
            ex.doppler_ransac(u, vr, rng=r)
    for other in (lambda r, m: r.uniform(-15, 15, m), lambda r, m: r.normal(4, 0.1, m)):
        r = np.random.default_rng(3)
        u = ex.unit_rays(r.uniform(-0.7, 0.7, 100), r.uniform(-0.26, 0.26, 100))
        vr = r.normal(0, 0.1, 100)
        vr[60:] = other(r, 40)
        v, inl = ex.doppler_ransac(u, vr, rng=r)
        assert np.linalg.norm(v) < 0.2 and inl[:60].mean() > 0.95
