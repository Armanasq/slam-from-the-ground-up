"""Global position and yaw cannot be measured by cameras and an IMU, so no estimator may gain information along them. The start is known
badly here (1 rad, 1 m, 10 m/s), because a start known well hides a gain: from 0.1 rad and 0.05 m/s the window's 516 times read as 1.05."""
import contextlib

import numpy as np
import pytest

from slamfoundry import _native, consistency, vio
from slamfoundry.core.lie_single import hat

WIDE = np.repeat([1.0, 1.0, 10.0, 5e-3, 0.05], 3)
NOISE = vio.Noise()


def basis(x, right):
    """The four directions at x in the coordinates of the window (phi on the right) or of the filter (theta on the left)."""
    N = vio.null_basis(x.R, x.p, x.v, [])
    if right:
        N[:3] = x.R.T @ N[:3]
    return N


def window_gain(seed, T, **kw):
    """The largest gain over the flight, looked at every 2 s."""
    sim = vio.simulate(T, seed=seed)
    w, worst = vio.Window(sim.cam, NOISE, **kw), 0.0
    for i, (k, ids, z) in enumerate(sim.frames):
        pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[k], w.X[-1].bg, w.X[-1].ba, NOISE) if i else None
        w.add(sim.t[k], ids, z, pim, None if i else vio.sim_state(sim, 0))
        if i == 0:
            w.set_prior(WIDE)
            N0 = basis(w.X[0], True)
        elif i % 20 == 0 or i == len(sim.frames) - 1:
            worst = max(worst, consistency.gauge_info(w.covariance(), basis(w.prior[2][-1], True), np.diag(WIDE**2), N0))
    return worst


def filter_gain(seed, T, **kw):
    sim = vio.simulate(T, seed=seed)
    x0, worst = vio.sim_state(sim, 0), 0.0
    f = vio.Filter(x0, np.diag(WIDE**2), NOISE, sim.cam, **kw)
    for n, (k, ids, z) in enumerate(sim.frames):
        for s in vio.imu_steps(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[n - 1][0]], sim.t[k]) if n else ():
            f.propagate_interval(*s)
        f.camera(n, ids, z)
        if n and (n % 20 == 0 or n == len(sim.frames) - 1):
            at = f.state()._replace(p=f.p_fe, v=f.v_fe) if f.fej else f.state()
            worst = max(worst, consistency.gauge_info(f.P[:15, :15], basis(at, False), np.diag(WIDE**2), basis(x0, False)))
    return worst


@pytest.mark.parametrize("seed", range(5))
def test_the_window_gains_nothing_along_position_and_yaw(seed):
    """The limit was set before the first run. Without first estimates the same five flights gain 211 to 529 times."""
    assert window_gain(seed, 20.0, fej=True) <= 1 + 1e-3


def test_the_probe_sees_a_window_that_gains():
    assert window_gain(1, 10.0, fej=False) > 10


def test_the_numpy_window_gains_nothing_either():
    with _native.off():
        assert window_gain(0, 5.0, fej=True) <= 1 + 1e-3


@pytest.mark.parametrize("seed", range(3))
def test_the_filter_gains_nothing_along_position_and_yaw(seed):
    """Without first estimates these flights gain 1028 to 1632 times."""
    assert filter_gain(seed, 20.0, fej=True) <= 1 + 1e-6


def test_the_probe_sees_a_filter_that_gains():
    assert filter_gain(1, 10.0, fej=False) > 10


def test_a_clone_keeps_the_propagated_position():
    """A position fix between the propagation and the image moves the estimate, not the first estimate that the propagation used."""
    sim = vio.simulate(0.2, seed=0)
    f = vio.Filter(vio.sim_state(sim, 0), 1e-2 * np.eye(15), NOISE, sim.cam, fej=True)
    for s in vio.imu_steps(sim.t, sim.gyro, sim.acc, 0.0, 0.1):
        f.propagate_interval(*s)
    propagated = f.p.copy()
    f.update_position(propagated + 0.1, 0.01)
    f.camera(0, *sim.frames[1][1:])
    assert np.linalg.norm(f.p - propagated) > 0.05
    assert np.array_equal(f.clones[0][1], f.p) and np.array_equal(f.clones[0][3], propagated)


def push(steps_at_first, n=None):
    """The largest change, in standard deviations, that marginalising a keyframe makes in the step the window would take next. Pixels wrong by 2 px, of
    which the window knows nothing, keep forces in it. steps_at_first=False: optimize takes its Jacobians at the estimate, marginalize at the first ones."""
    sim = vio.simulate(3.0, seed=2, n_landmarks=200, sigma_px=2.0)
    w, change = vio.Window(sim.cam, NOISE, 4, iters=30, huber=1e9, fej=True), []
    marginalize, w.marginalize = w.marginalize, lambda: None

    def step():
        w.fej = steps_at_first
        H, g, _, _ = w._reduced()
        w.fej = True
        C = np.linalg.inv(H)
        return C @ g / np.sqrt(np.diag(C))

    for i, (k, ids, z) in enumerate(sim.frames[:n]):
        pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[k], w.X[-1].bg, w.X[-1].ba, NOISE) if i else None
        w.fej = steps_at_first
        w.add(sim.t[k], ids, z, pim, None if i else vio.sim_state(sim, 0))
        w.fej = True
        if i == 0:
            w.set_prior(np.repeat([1e-2, 1e-3, 0.05, 5e-3, 0.05], 3))
        if len(w.X) > w.n_win:
            before = step()
            marginalize()
            change.append(np.abs(step() - before[15:]).max())
    return max(change)


@pytest.mark.parametrize("native", [True, False])
def test_marginalisation_does_not_push_the_window(native):
    """Eliminating the oldest keyframe is exact algebra, so the step of the others stays what it was, if the prior and optimize take the Jacobians at the same
    place. With optimize at the estimate and the prior at the first estimates, a marginalisation changes it by up to 0.13 standard deviations."""
    with _native.off() if not native else contextlib.nullcontext():
        assert push(True, None if native else 12) < 1e-6
    if native:
        assert push(False) > 0.05


@pytest.mark.parametrize("seed", range(3))
def test_a_keyframe_tied_by_one_landmark_leaves_no_false_information(seed):
    """One stereo landmark fixes three of a pose's six directions. When such a keyframe leaves a window without an IMU, its block cannot be inverted, and
    rounding divided by rounding makes the prior's Hessian negative (-0.9 on MH_03), if the inverse is not refused as singular, as it is here. Information
    cannot be negative; -0.01 is that of 10 rad or 10 m."""
    sim = vio.simulate(4.0, seed=seed, n_landmarks=300)
    w, least = vio.Window(sim.cam, NOISE, 5, imu=False, fej=True), 0.0
    for i, (k, ids, z) in enumerate(sim.frames):
        if i in (8, 14, 20):                                      # stereo, and seen by the keyframe before
            one = [n for n in range(len(ids)) if ids[n] in w.key and np.isfinite(z[n, 2])][:1]
            ids, z = ids[one], z[one]
        w.add(sim.t[k], ids, z, None, vio.sim_state(sim, k))
        if i == 0:
            w.set_prior(np.repeat([1e-3, 1e-3, 0.05, 5e-3, 0.05], 3))
        least = min(least, np.linalg.eigvalsh(w.prior[0])[0])
    print(least)
    assert least > -1e-2


def test_a_stereo_only_window_at_rest_stays_tied_and_keeps_its_gauge():
    """A camera at rest sees the same points for ever. A window without an IMU that marginalises them with its oldest keyframe leaves nothing to tie
    the later keyframes to the earlier ones: on V2_01 the information on the global pose fell from 2e3 to 8e-9 at keyframe 20. So neighbours must go
    on sharing points, and along the six rigid motions the prior must hold what the start's prior said, on the keyframe that is now the oldest."""
    sim = vio.simulate(0.2, seed=0, n_landmarks=200)
    k, ids, z = sim.frames[0]
    w, rng = vio.Window(sim.cam, NOISE, 4, imu=False), np.random.default_rng(0)
    for i in range(14):
        w.add(0.1 * i, ids, z + rng.normal(0, 0.3, z.shape), None, None if i else vio.sim_state(sim, k))
        if i == 0:
            w.set_prior(np.repeat([1e-3, 1e-3, 0.05, 5e-3, 0.05], 3))
            continue
        assert w.report.status != "singular"
        assert min(len(set(a) & set(b) & set(w.L)) for (a, _), (b, _) in zip(w.obs[:-1], w.obs[1:])) >= 3
        if i >= w.n_win:
            H, _, xl = w.prior
            G = np.zeros((len(H), 6))                             # every keyframe of the prior moved by one translation, one rotation
            for j, x in enumerate(xl):
                G[15 * j:15 * j + 3, 3:] = x.R.T
                G[15 * j + 3:15 * j + 6] = np.hstack([np.eye(3), -hat(x.p)])
            assert np.allclose(np.linalg.eigvalsh(G.T @ H @ G), np.linalg.eigvalsh(1e6 * G[:6].T @ G[:6]), rtol=1e-6)
