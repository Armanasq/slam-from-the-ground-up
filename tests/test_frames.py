"""slamfoundry.core.frames.TransformBuffer: design row 1.2 (C.6) and the buffer's contract.

1.2 (a), known answer: for motion at constant body twist, X(t) = X0 Exp(t xi), the SE(3) geodesic between two samples
is the trajectory itself, so interpolating at held-out stamps must give X0 Exp(t xi) exactly; the reference is
computed in mpmath at 50 digits (tests/lie_reference.py). Floor: float64 rounding of the poses, ~1e-16 relative.
Pass: <= 1e-12 relative (Frobenius).
1.2 (b), consistency: on the held-out EuRoC V1_03_difficult Vicon stream with every other sample dropped, compared
with evo's interpolation at the dropped stamps. As pre-registered, (b) cannot pass for the geodesic: evo interpolates
rotation by SLERP and translation along the chord (SO(3) x R^3, evo/core/trajectory.py:514), a different method. So the
like-for-like comparison is this buffer's method="so3xr3" against evo, to 1e-12; the geodesic-versus-chord gap on the
same data is measured and printed, not asserted. Default extrapolation must raise.
"""
import os
from pathlib import Path
import numpy as np
import pytest
import lie_reference as R
from slamfoundry.core import lie
from slamfoundry.core.frames import TransformBuffer, interpolate_poses, ExtrapolationError, StaleDataError

T0_NS = 1_403_715_273_262_142_976          # an EuRoC-sized absolute stamp: the buffer must only use differences
XI = np.array([2.0, -0.5, 0.3, 0.4, -3.0, 1.2])     # body twist per second: 2 m/s, |omega| = 3.3 rad/s


def _truth_mp(X0, t_sec):
    """X0 Exp(t xi) in mpmath at 50 digits, rounded to float64."""
    return R._np(R._mp_mat(X0) * R.exp_mp("SE(3)", t_sec * XI))


def _stream(seed, n, lo_ms, hi_ms):
    rng = np.random.default_rng(seed)
    stamps = T0_NS + np.r_[0, np.cumsum(rng.integers(lo_ms * 10**6, hi_ms * 10**6, n - 1))].astype(np.int64)
    X0 = lie.exp_se3(R.sample("SE(3)", 1, seed)[0])
    T = np.stack([_truth_mp(X0, (s - T0_NS) / 1e9) for s in stamps])
    return X0, stamps, T


@pytest.mark.parametrize("lo_ms,hi_ms", [(5, 15), (300, 900)])
def test_1_2a_geodesic_is_exact_for_constant_twist(lo_ms, hi_ms):
    """Every other sample dropped; interpolate at the dropped stamps. Geodesic interpolation is exact only while the
    rotation between kept neighbours is below pi (beyond it Log no longer returns the true twist), i.e. kept samples
    < pi / 3.3 rad/s = 0.95 s apart. The slow case therefore draws spacings of 300-450 ms (kept pairs <= 0.9 s), and
    the condition is asserted."""
    X0, stamps, T = _stream(1, 41, lo_ms, hi_ms // 2 if hi_ms > 100 else hi_ms)
    keep, held = stamps[::2], stamps[1::2]
    assert np.diff(keep).max() * 1e-9 * np.linalg.norm(XI[3:]) < np.pi
    got = interpolate_poses(keep, T[::2], held)
    err = max(R.rel(g, _truth_mp(X0, (h - T0_NS) / 1e9)) for g, h in zip(got, held))
    assert err <= 1e-12, err


def test_the_1_2a_check_catches_a_wrong_method():
    """Rule 8: the chord-and-SLERP method is not exact on a helix, so the same check must fail it, by orders of
    magnitude at 10 ms spacing (its error is O(dt^2 |omega| |v|) ~ 1e-5)."""
    X0, stamps, T = _stream(2, 21, 5, 15)
    got = interpolate_poses(stamps[::2], T[::2], stamps[1::2], method="so3xr3")
    err = max(R.rel(g, _truth_mp(X0, (h - T0_NS) / 1e9)) for g, h in zip(got, stamps[1::2]))
    assert err > 1e-8, err


def test_extrapolation_raises_by_default_and_the_other_policies_are_exact():
    X0, stamps, T = _stream(3, 11, 5, 15)
    for q in (stamps[0] - 1, stamps[-1] + 1):                         # one nanosecond outside
        with pytest.raises(ExtrapolationError):
            interpolate_poses(stamps, T, np.int64(q))
    tf = TransformBuffer()
    tf.set_dynamic("world", "body", stamps, T)
    with pytest.raises(ExtrapolationError):
        tf.lookup("world", "body", np.int64(stamps[-1] + 1))
    q = np.int64(stamps[-1] + 20_000_000)                             # 20 ms past the end
    assert np.array_equal(interpolate_poses(stamps, T, q, extrapolate="hold"), T[-1])
    twist = interpolate_poses(stamps, T, q, extrapolate="twist")       # constant twist continues the helix exactly
    assert R.rel(twist, _truth_mp(X0, (q - T0_NS) / 1e9)) <= 1e-12
    assert np.array_equal(interpolate_poses(stamps, T, stamps), T)       # a sample's own stamp gives the sample


def test_stamps_must_be_integer_nanoseconds():
    X0, stamps, T = _stream(4, 5, 5, 15)
    with pytest.raises(TypeError):
        interpolate_poses(stamps * 1e-9, T, stamps[1] * 1e-9)
    with pytest.raises(ValueError):
        interpolate_poses(stamps[::-1].copy(), T, stamps[1])


def test_stamps_at_the_two_ends_of_int64():
    """The difference of two int64 stamps need not fit into int64. By hand: x goes from 0 to 10 m over the whole range, so it is 5 at stamp 0,
    7.5 at 2^62 and 2.5 at -2^62."""
    lo, hi = -2**63 + 1, 2**63 - 1
    t = np.array([lo, hi])
    T = np.stack([np.eye(4)] * 2)
    T[1, 0, 3] = 10
    q = np.array([0, 2**62, -2**62, lo, hi])
    for method in ("se3", "so3xr3"):
        assert np.allclose(interpolate_poses(t, T, q, method)[:, 0, 3], [5, 7.5, 2.5, 0, 10], atol=1e-12)
    with pytest.raises(StaleDataError):                        # the gap is 2^64 - 2 ns, as an int64 difference -2
        interpolate_poses(t, T, np.array(0), max_gap_ns=10**9)
    assert interpolate_poses(t, T, np.array(0), max_gap_ns=2**64 - 2)[0, 3] == pytest.approx(5)
    # past one end by more than int64 holds: from two samples at the bottom to the top, 2^64 - 3 ns further
    low = np.array([lo, lo + 1])
    with pytest.raises(StaleDataError):
        interpolate_poses(low, T, np.array(hi), extrapolate="hold", max_gap_ns=10**9)
    assert interpolate_poses(low, T, np.array(hi), extrapolate="hold")[0, 3] == 10
    with pytest.raises(StaleDataError):
        interpolate_poses(np.array([lo]), T[:1], np.array(hi), extrapolate="hold", max_gap_ns=10**9)


def test_stale_data():
    """A 200 ms dropout with max_gap 50 ms: a stamp inside it raises, stamps on either side do not; a 'latest' lookup
    refuses data older than max_age."""
    X0, stamps, T = _stream(5, 60, 8, 12)
    cut = (stamps > stamps[20]) & (stamps < stamps[20] + 200_000_000)
    s, P = stamps[~cut], T[~cut]
    gap_mid = np.int64(stamps[20] + 100_000_000)
    assert interpolate_poses(s, P, gap_mid).shape == (4, 4)          # without max_gap the gap is bridged silently
    with pytest.raises(StaleDataError):
        interpolate_poses(s, P, gap_mid, max_gap_ns=50_000_000)
    ok = interpolate_poses(s, P, np.array([stamps[5], stamps[50]]), max_gap_ns=50_000_000)
    assert ok.shape == (2, 4, 4)
    tf = TransformBuffer()
    tf.set_dynamic("world", "body", s, P, max_gap_ns=50_000_000)
    with pytest.raises(StaleDataError):
        tf.lookup("world", "body", gap_mid)
    t, Tl = tf.lookup_latest("world", "body", now=s[-1] + 10_000_000, max_age_ns=50_000_000)
    assert t == s[-1] and np.array_equal(Tl, P[-1])
    with pytest.raises(StaleDataError):
        tf.lookup_latest("world", "body", now=s[-1] + 60_000_000, max_age_ns=50_000_000)


def test_frame_chains():
    """world -> body (time-indexed), body -> cam0 and body -> cam1 (static), world -> map (static). Known answers by
    composing the same matrices by hand."""
    X0, stamps, T = _stream(6, 21, 5, 15)
    Tbc0 = lie.exp_se3(np.array([0.1, 0.0, -0.05, 0.0, 0.02, 1.5]))
    Tbc1 = lie.exp_se3(np.array([0.1, 0.11, -0.05, 0.0, 0.02, 1.5]))
    Twm = lie.exp_se3(np.array([5.0, 1.0, 0.0, 0.0, 0.0, 0.3]))
    tf = TransformBuffer()
    tf.set_dynamic("world", "body", stamps, T)
    tf.set_static("body", "cam0", Tbc0)
    tf.set_static("body", "cam1", Tbc1)
    tf.set_static("world", "map", Twm)
    q = stamps[1:-1:3]
    Twb = interpolate_poses(stamps, T, q)
    assert np.allclose(tf.lookup("world", "cam0", q), Twb @ Tbc0, rtol=0, atol=1e-14)
    assert np.allclose(tf.lookup("cam0", "world", q), lie.inv_se3(Twb @ Tbc0), rtol=0, atol=1e-13)
    assert np.allclose(tf.lookup("map", "cam1", q), lie.inv_se3(Twm) @ Twb @ Tbc1, rtol=0, atol=1e-13)
    # cam0 <- cam1 shares the ancestor body: the time-indexed edge above it is never evaluated, so any stamp works
    far = np.int64(stamps[-1] + 10**12)
    assert np.allclose(tf.lookup("cam0", "cam1", far), lie.inv_se3(Tbc0) @ Tbc1, rtol=0, atol=1e-15)
    assert np.allclose(tf.lookup("cam0", "cam1"), lie.inv_se3(Tbc0) @ Tbc1, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        tf.lookup("world", "cam0")                                       # time-indexed path, no stamp
    with pytest.raises(LookupError):
        tf.lookup("world", "nowhere", q)
    with pytest.raises(ValueError):
        tf.set_static("cam0", "body", np.eye(4))                         # body already has a parent
    with pytest.raises(ValueError):
        tf.set_static("cam0", "world", np.eye(4))                        # would close a cycle
    for k, (s, P) in enumerate(zip(stamps, T)):                          # streaming add equals the batch edge
        tf2 = tf2 if k else TransformBuffer()
        tf2.add("world", "body", s, P)
    assert np.array_equal(tf2.lookup("world", "body", q), tf.lookup("world", "body", q))


def _evo_interpolate(stamps, T, query):
    from evo.core.trajectory import PoseTrajectory3D
    from slamfoundry.pose import R_to_quat
    sec = (stamps - stamps[0]) / 1e9                  # relative seconds: evo's float fraction keeps ~1e-14
    tr = PoseTrajectory3D(T[:, :3, 3], np.array([R_to_quat(M[:3, :3]) for M in T]), sec)
    return tr.interpolate((query - stamps[0]) / 1e9).poses_se3


def test_so3xr3_equals_evo_on_a_synthetic_stream():
    X0, stamps, T = _stream(7, 41, 5, 15)
    q = stamps[1::2]
    ours = interpolate_poses(stamps[::2], T[::2], q, method="so3xr3")
    theirs = np.stack(_evo_interpolate(stamps[::2], T[::2], q))
    assert np.abs(ours - theirs).max() <= 1e-12


HELD_OUT = Path(os.environ.get("SLAM_EXTRA", "/nonexistent")) / "euroc" / "V1_03_difficult" / "mav0" / "vicon0"


@pytest.mark.skipif(not (HELD_OUT / "data.csv").exists(), reason="held-out EuRoC V1_03_difficult not fetched yet")
def test_1_2b_vicon_held_out_against_evo():
    from slamfoundry.io import euroc
    v = euroc.vicon("V1_03_difficult", Path(os.environ["SLAM_EXTRA"]) / "euroc")
    keep = np.arange(0, len(v), 2)
    held = np.arange(1, len(v) - 1, 2)
    q = v.stamps[held]
    ours = v[keep].at(q, method="so3xr3")
    theirs = np.stack(_evo_interpolate(v.stamps[keep], v.T[keep], q))
    diff = np.abs(ours - theirs).max()
    geo = v[keep].at(q)
    gap = np.abs(geo[:, :3, 3] - ours[:, :3, 3]).max()
    miss = np.abs(ours[:, :3, 3] - v.T[held, :3, 3]).max()
    print(f"\n1.2(b) V1_03 Vicon, {len(q)} held-out stamps: so3xr3 vs evo {diff:.1e}; geodesic vs chord {gap:.1e} m; "
          f"interpolated vs measured position (motion between samples plus Vicon noise) max {miss:.1e} m")
    assert diff <= 1e-12
    with pytest.raises(ExtrapolationError):
        v.at(np.int64(v.stamps[-1] + 1))


def test_a_transform_that_is_not_rigid_is_refused():
    """In each place where a transform enters the tree; nothing is stored then. Three decimals are enough."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = lie.exp_so3([0.3, -0.7, 1.1]), [1, 2, 3]
    for bad, says in ((np.diag([1.0, 2.0, 1.0, 1.0]), "3.0e"), (T.T, "transposed"), (np.diag([1.0, 1.0, -1.0, 1.0]), "reflection"),
                      (np.full((4, 4), np.nan), "not finite")):
        tf = TransformBuffer()
        with pytest.raises(ValueError, match=says):
            tf.set_static("body", "cam", bad)
        with pytest.raises(ValueError, match=says):
            tf.set_dynamic("world", "body", [0, 10], np.stack([T, bad]))
        tf.add("world", "body", 0, T)
        with pytest.raises(ValueError, match=says):
            tf.add("world", "body", 10, bad)
        assert tf.frames() == {"world", "body"} and tf.latest_stamp("world", "body") == 0
    tf.set_static("body", "cam", np.round(T, 3))
