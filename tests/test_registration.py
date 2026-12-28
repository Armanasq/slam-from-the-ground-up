"""Chapter 24 checks. Known answers: Barfoot's worked Example 9.1 (pdf p. 411), finite differences, transforms we
apply ourselves, and a corridor whose unobservable direction follows by hand."""
from contextlib import nullcontext
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from slamfoundry import _native, pose, registration as rg
from slamfoundry.eval import umeyama

rng = np.random.default_rng(24)


def test_barfoot_example_9_1():
    # Barfoot (2nd ed.) Example 9.1: centres of the faces of a prism, matched to the opposite faces
    e = np.eye(3)
    p = np.array([3 * e[0], 2 * e[1], e[2], -3 * e[0], -2 * e[1], -e[2]])
    y = -p
    _, C, r = umeyama(p, y, with_scale=False)
    assert np.allclose(C, np.diag([-1, -1, 1]), atol=1e-12) and np.allclose(r, 0)
    J = 0.5 * ((y - p @ C.T) ** 2).sum()
    assert abs(J - 4) < 1e-12
    # Gao's rule (det R < 0: take -R, pdf p. 185) returns a rotation, but not the best one here
    U, _, Vt = np.linalg.svd(y.T @ p)
    R_gao = U @ Vt
    R_gao = -R_gao if np.linalg.det(R_gao) < 0 else R_gao
    assert np.linalg.det(R_gao) > 0 and 0.5 * ((y - p @ R_gao.T) ** 2).sum() > 4 + 1


def test_point_to_plane_jacobian_by_finite_differences():
    P, Q = rng.normal(size=(50, 3)) * 5, rng.normal(size=(50, 3)) * 5
    N = rng.normal(size=(50, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    J = np.hstack([N, np.cross(P, N)])
    h = 1e-7
    for k in range(6):
        xi = np.zeros(6); xi[k] = h
        Pk = pose.transform(rg.apply_update(xi, np.eye(4)), P)
        num = (np.einsum("ij,ij->i", N, Pk - Q) - np.einsum("ij,ij->i", N, P - Q)) / h
        assert np.allclose(num, J[:, k], atol=1e-5)


def test_information_step_reduces_to_point_to_plane():
    P, Q = rng.normal(size=(80, 3)) * 5, rng.normal(size=(80, 3)) * 5
    N = rng.normal(size=(80, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    a, Ha = rg.point_to_plane_step(P, Q, N)
    b, Hb = rg.information_step(P, Q, np.einsum("ni,nj->nij", N, N))
    assert np.allclose(a, b) and np.allclose(Ha, Hb)


def _box_room(n=6000):
    """Points on the six faces of a 20 x 14 x 6 m box plus two pillars: every direction is constrained."""
    pts = []
    for ax, val in [(0, -10), (0, 10), (1, -7), (1, 7), (2, 0), (2, 6)]:
        q = rng.uniform([-10, -7, 0], [10, 7, 6], size=(n // 6, 3)); q[:, ax] = val; pts.append(q)
    for cx, cy in [(3, 2), (-4, -3)]:
        a = rng.uniform(0, 2 * np.pi, 400); z = rng.uniform(0, 6, 400)
        pts.append(np.c_[cx + 0.5 * np.cos(a), cy + 0.5 * np.sin(a), z])
    return np.vstack(pts)


def test_register_recovers_known_transform():
    P = _box_room()
    T_true = pose.make_T(Rotation.from_euler("zyx", [4, 1, -1], degrees=True).as_matrix(), [0.4, -0.3, 0.1])
    tgt, src = rg.Cloud(pose.transform(T_true, P)), rg.Cloud(P)
    for m in ("point_to_point", "point_to_plane", "gicp"):
        T, _ = rg.register(src, tgt, method=m, max_dist=2.0, max_iter=200, tol=1e-10)
        dt, dr = rg.pose_error(T, T_true)
        assert dt < 1e-6 and dr < 1e-6, (m, dt, dr)
    T, _ = rg.register(src, rg.NDTMap(tgt.P, cell=2.0), method="ndt", max_iter=100)
    dt, dr = rg.pose_error(T, T_true)
    assert dt < 0.05 and dr < np.radians(0.2), ("ndt", dt, dr)


def test_corridor_is_unobservable_along_its_axis():
    # walls y = +-2, floor z = 0, ceiling z = 3: every normal is along y or z, so H_tt has no x information
    q = rng.uniform([-30, -2, 0], [30, 2, 3], size=(8000, 3))
    q[:2000, 1], q[2000:4000, 1], q[4000:6000, 2], q[6000:, 2] = -2, 2, 0, 3
    c = rg.Cloud(q)
    c.N = np.repeat([[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], 2000, axis=0).astype(float)   # exact normals
    H, n = rg.point_to_plane_hessian(c, c, np.eye(4))
    lam, V = rg.translation_information(H)
    assert lam[0] / n < 1e-6 and abs(V[0, 0]) > 0.999


def test_deskew_undoes_simulated_motion():
    p_ref = rng.uniform([-30, -30, -2], [30, 30, 5], size=(5000, 3))
    s = rng.uniform(0, 1, 5000)
    v, w = np.array([10.0, 0.3, 0.0]), np.array([0.0, 0.0, 0.4])
    tau = (s - 0.5) * 0.1
    meas = np.array([pose.rotvec_to_R(w * t).T @ (p - v * t) for p, t in zip(p_ref, tau)])
    assert np.abs(rg.deskew(meas, s, v, w) - p_ref).max() < 1e-9
    assert np.abs(meas - p_ref).max() > 0.4          # the simulated skew is not negligible


def test_sweep_fraction():
    P = np.array([[-1.0, -0.0175, 0], [1.0, 0.0, 0], [0.0, 1.0, 0]])     # just past 180 deg, 0 deg, 90 deg
    s = rg.sweep_fraction(P, seam_deg=180.0, ccw=True)
    assert np.allclose(s, [np.degrees(np.arctan(0.0175)) / 360, 0.5, 0.75], atol=1e-9)


def test_register_says_how_it_ended_and_which_way_it_can_slide():
    """A corridor along x without ends: nothing holds x. With an end wall every direction is held."""
    rng = np.random.default_rng(0)

    def scan(end):
        n = 3000
        P = np.c_[rng.uniform(-20, 20, n), rng.uniform(-1.5, 1.5, n), rng.uniform(-1, 1, n)]
        k = rng.integers(0, 4 + end, n)
        for w, (a, s) in enumerate(((1, -1.5), (1, 1.5), (2, -1), (2, 1), (0, 20))):
            P[k == w, a] = s
        return rg.Cloud(P + rng.normal(0, 0.005, P.shape))
    _, h = rg.register(scan(0), scan(0))
    assert h["weakest"][0] < 0.02 and abs(h["weakest"][1][0]) > 0.99
    _, h = rg.register(scan(1), scan(1))
    assert h["weakest"][0] > 0.1 and h["stopped"] in ("tol", "max_iter")
    far = scan(1)
    _, h = rg.register(rg.Cloud(far.P + 500), far)
    assert h["stopped"] == "too_few_pairs" and h["weakest"] is None
    assert rg.register(far, far, max_iter=1, T0=pose.make_T(np.eye(3), [0.1, 0, 0]))[1]["stopped"] == "max_iter"


def test_the_weakest_direction_does_not_depend_on_where_the_world_begins():
    """The same corridor and the same closed room, 1 km from the origin of the target's frame: a change of coordinates cannot
    change what holds the scan."""
    rng = np.random.default_rng(0)

    def scan(walls, off):
        P, k = np.c_[rng.uniform(-20, 20, 3000), rng.uniform(-1.5, 1.5, 3000), rng.uniform(-1, 1, 3000)], rng.integers(0, len(walls), 3000)
        for w, (a, s) in enumerate(walls):
            P[k == w, a] = s
        return rg.Cloud(P + rng.normal(0, 0.005, P.shape) + off)
    corridor = ((1, -1.5), (1, 1.5), (2, -1), (2, 1))
    for off in ([0, 0, 0], [0, 1000, 0], [700, 0, -700]):
        s, v = rg.register(scan(corridor, off), scan(corridor, off))[1]["weakest"]
        assert s < 0.02 and abs(v[0]) > 0.99, off
        assert rg.register(scan(corridor + ((0, 20),), off), scan(corridor + ((0, 20),), off))[1]["weakest"][0] > 0.1, off


@pytest.mark.parametrize("compiled", [True, False])
def test_a_perfect_floor_gives_back_the_guess(compiled):
    """All normals are (0, 0, 1) to the bit, so the sums hold three of six directions and have no inverse. The guess comes back, with the reason."""
    P = np.c_[np.random.default_rng(0).uniform(-5, 5, (2000, 2)), np.zeros(2000)]
    T0 = pose.make_T(np.eye(3), [0.1, 0, 0])
    with nullcontext() if compiled else _native.off():
        T, h = rg.register(rg.Cloud(P[:1000]), rg.Cloud(P[1000:]), T0)
    assert np.array_equal(T, T0) and h["stopped"] == "too_few_pairs" and h["inliers"] == 0 and h["H"] is None and h["weakest"] is None


def test_ndt_without_overlap_says_too_few_pairs():
    P = np.random.default_rng(0).uniform(-10, 10, (4000, 3))
    T, h = rg.register(rg.Cloud(P + 500), rg.NDTMap(P, 2.0), method="ndt")
    assert h["stopped"] == "too_few_pairs" and h["weakest"] is None and np.array_equal(T, np.eye(4))


def test_a_registration_that_gives_up_returns_the_guess():
    """A few points of a floor leave x, y and yaw to its roughness, and in the 38th step they walk off its edge. What
    comes back is the guess, not that step."""
    r = np.random.default_rng(0)
    floor = rg.Cloud(np.c_[r.uniform(-3, 3, (3000, 2)), r.normal(0, 0.02, 3000)])
    r = np.random.default_rng(0)
    src = rg.Cloud(np.c_[r.uniform(-3, 3, (24, 2)), 0.5 + r.normal(0, 0.05, 24)])
    T, h = rg.register(src, floor, max_dist=0.6)
    assert h["stopped"] == "too_few_pairs" and h["iterations"] > 1 and np.array_equal(T, np.eye(4))


@pytest.mark.parametrize("scale, size", [(1.0, 0.5), ([1e9, 1e-3, 1e9], 1e-3)])       # the second has more voxels than fit in one number
def test_voxel_downsample_against_a_loop(scale, size):
    P = np.random.default_rng(0).normal(size=(400, 3)) * scale
    P[200:] = P[:200] + 1e-6 * size
    cells = {}
    for p in P:
        cells.setdefault(tuple(np.floor(p / size)), []).append(p)
    out = rg.voxel_downsample(P, size)
    assert np.allclose(out, [np.mean(cells[c], 0) for c in sorted(cells)], rtol=1e-12, atol=1e-12) and len(out) == len(cells) < 400
    assert rg.voxel_downsample(P[:0], size).shape == (0, 3)
