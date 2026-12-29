"""Three defects found by the review of 2026-12-22, each with an answer from outside slamfoundry."""
import numpy as np
import pytest
from scipy.stats import kstest

from slamfoundry import certify, eval as ev, graph, opt
from slamfoundry.pose import inv_T


# ---- eval.associate: the nearest estimate wins, not the first ----

def test_associate_keeps_the_nearest_of_several_estimates():
    i, j = ev.associate(np.array([0.0, 1.0, 2.0]), np.array([0.6, 0.98, 1.3, 2.02]), max_dt=0.45)
    assert i.tolist() == [1, 2] and j.tolist() == [1, 3]


def test_associate_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        tr, te = np.sort(rng.uniform(0, 10, 20)), np.sort(rng.uniform(0, 10, 60))
        near = np.abs(te[:, None] - tr).argmin(1)
        want = {}
        for k, r in enumerate(near):
            if abs(te[k] - tr[r]) <= 0.2 and (r not in want or abs(te[k] - tr[r]) < abs(te[want[r]] - tr[r])):
                want[r] = k
        i, j = ev.associate(tr, te, 0.2)
        got = dict(zip(i.tolist(), j.tolist()))
        assert {r: got.get(r) for r in want} == want and len(set(got.values())) == len(got)
        for r in set(got) - set(want):                   # only an estimate that lost its nearest time to a closer one is given another
            k = got[r]
            assert near[k] in want and want[near[k]] != k and abs(te[k] - tr[r]) <= 0.2


# ---- certify.langevin: the density on SO(3), volume element included ----

@pytest.mark.parametrize("kappa", [0.3, 5.0, 100.0, 1e5])
def test_langevin_3d_angle_has_the_exact_distribution(kappa):
    R = certify.langevin(20000, kappa, 3, np.random.default_rng(1))
    assert np.abs(R @ np.swapaxes(R, 1, 2) - np.eye(3)).max() < 1e-12 and np.all(np.linalg.det(R) > 0)
    # |R - I|_F = 2 sqrt(2) sin(theta / 2) keeps its digits at small angles, unlike the trace
    th = 2 * np.arcsin(np.clip(np.linalg.norm(R - np.eye(3), axis=(1, 2)) / np.sqrt(8), 0, 1))
    g = np.linspace(0, min(np.pi, 12 / np.sqrt(2 * kappa)), 200001)
    p = np.exp(2 * kappa * (np.cos(g) - 1)) * (1 - np.cos(g))
    c = np.r_[0, np.cumsum((p[1:] + p[:-1]) / 2)]
    assert kstest(th, lambda x: np.interp(x, g, c / c[-1])).pvalue > 1e-3


def test_langevin_3d_small_noise_is_gaussian_with_the_stated_precision():
    """kappa |R - I|^2 = 2 kappa theta^2 is chi-square with 3 degrees of freedom for small noise: mean 3 (the recipe gave 1)."""
    R = certify.langevin(40000, np.full(40000, 1e4), 3, np.random.default_rng(2))
    assert abs((1e4 * ((R - np.eye(3)) ** 2).sum((1, 2))).mean() - 3) < 5 * np.sqrt(6 / 40000)


# ---- graph.read_g2o: information about the quaternion's vector part, as g2o means it ----

def test_g2o_quaternion_information(tmp_path):
    """The cost of a small residual equals g2o's own, e^T Omega e with e = (t, q_xyz) (g2o edge_se3.cpp:63,
    isometry3d_mappings.cpp:97), for an Omega with every cross term."""
    from scipy.spatial.transform import Rotation
    A = np.random.default_rng(3).normal(size=(6, 6))
    Om = A @ A.T + 6 * np.eye(6)
    tri = " ".join(f"{x:.17g}" for x in Om[np.triu_indices(6)])
    f = tmp_path / "two.g2o"
    f.write_text("VERTEX_SE3:QUAT 0 0 0 0 0 0 0 1\nVERTEX_SE3:QUAT 1 1 2 3 0 0 0 1\n"
                 f"EDGE_SE3:QUAT 0 1 1 2 3 0 0 0 1 {tri}\n")
    g = graph.read_g2o(f, rot_info="quaternion")
    Z, L = g["factors"][0][2:]
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = Rotation.from_rotvec([1e-5, -2e-5, 3e-5]).as_matrix(), [2e-5, 1e-5, -1e-5]
    e = np.r_[E[:3, 3], Rotation.from_matrix(E[:3, :3]).as_quat()[:3]]
    r = L @ g["G"].log(inv_T(Z) @ (Z @ E))
    assert abs(r @ r / (e @ Om @ e) - 1) < 1e-4
    old = graph.read_g2o(f)
    assert np.array_equal(old["info"][0], Om)                       # the default is untouched
    with pytest.raises(ValueError):
        graph.read_g2o(f, rot_info="euler")
