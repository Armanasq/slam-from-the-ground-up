"""slamkit.core.lie against an independent reference (tests/lie_reference.py: definitions in mpmath at 50 digits),
on fresh seeds and at every branch point, plus the convention it states and the batching promise.

Bound 1e-13 relative is the design's pre-registered row 1.1 (docs/plan/2026-12-21-slamkit2-design.md, C.6); the
reference floor is ~1e-45 and float64 rounding of one element is ~1e-16, so the bound sits three decades above what a
correct implementation reaches and seven below what a lost branch gives (the must-fail cases below measure both)."""
import numpy as np
import pytest
import lie_reference as R
from slamkit.core import lie as L

GROUPS = {"SO(3)": L.SO3, "SE(3)": L.SE3, "Sim(3)": L.Sim3, "SE(2)": L.SE2, "SE_2(3)": L.SE23}
FUNCS = ("exp", "log", "Ad", "jl", "jr", "jl_inv", "jr_inv")


def _worst(G, taus, module=L):
    worst = {}
    for tau in taus:
        for k, v in R.errors(module, G, tau).items():
            worst[k] = max(worst.get(k, 0.0), v)
    return worst


@pytest.mark.parametrize("G", list(GROUPS))
def test_every_function_matches_the_reference(G):
    """40 tangents per group, angle log-uniform in [1e-12, pi - 1e-6], seed 7 (the sweep in tools/lie_precision.py
    uses 1100-1104 and 10^4 samples)."""
    worst = _worst(G, R.sample(G, 40, 7))
    assert max(worst.values()) <= 1e-13, worst


def _at(G, th):
    """A tangent with rotation angle exactly th (SE(2): signed), fixed axis and translation."""
    ax = np.array([0.36, -0.48, 0.8])
    w = th * ax
    return {"SO(3)": w, "SE(3)": np.r_[1.0, -2.0, 0.5, w], "Sim(3)": np.r_[1.0, -2.0, 0.5, w, 0.3],
            "SE(2)": np.r_[1.0, -2.0, th], "SE_2(3)": np.r_[1.0, -2.0, 0.5, 0.2, 0.1, -3.0, w]}[G]


BRANCHES = [1e-12, 1e-8 * (1 - 1e-9), 1e-8 * (1 + 1e-9), 1e-4, L.SERIES_BELOW * (1 - 1e-12), L.SERIES_BELOW,
            L.SERIES_BELOW * (1 + 1e-12), np.pi / 2 - 1e-12, np.pi / 2 + 1e-12, np.pi - 1e-6, np.pi - 1e-9]


@pytest.mark.parametrize("G", list(GROUPS))
def test_branch_points(G):
    """Both sides of every threshold in the code and in slamkit 1's copies (1e-8, 1e-4, 0.2), of log's 90-degree
    switch, and up to pi - 1e-9."""
    worst = _worst(G, [_at(G, th) for th in BRANCHES])
    assert max(worst.values()) <= 1e-13, worst


@pytest.mark.parametrize("G", ["SO(3)", "SE(3)", "Sim(3)", "SE_2(3)"])
def test_log_at_exactly_pi_is_a_valid_logarithm(G):
    """At pi the axis sign is arbitrary, so the check is Exp(Log(X)) = X and |theta| = pi."""
    grp = GROUPS[G]
    X = R.exp(G, _at(G, np.pi))
    t = grp.log(X)
    assert abs(np.linalg.norm(t[R.ROT[G]]) - np.pi) < 1e-15
    assert R.rel(grp.exp(t), X) < 1e-15


@pytest.mark.parametrize("G", list(GROUPS))
@pytest.mark.parametrize("f", FUNCS)
def test_a_stack_equals_its_slices_bit_for_bit(G, f):
    grp = GROUPS[G]
    taus = R.sample(G, 25, 11)
    taus[0] *= 0.0
    arg = grp.exp(taus) if f in ("log", "Ad") else taus
    fn = getattr(grp, f)
    whole = fn(arg)
    assert np.array_equal(whole, np.stack([fn(a) for a in arg]))
    assert np.array_equal(fn(arg.reshape(5, 5, *arg.shape[1:])), whole.reshape(5, 5, *whole.shape[1:]))


@pytest.mark.parametrize("G", list(GROUPS))
def test_the_convention(G):
    """Right perturbation and the stated Jacobian identities, by central differences independent of the closed forms:
    Log(Exp(tau)^-1 Exp(tau + h e_i)) / h -> column i of Jr(tau) [@sola2018micro, p. 10, eq. 70], and
    Jl(tau) = Ad(Exp tau) Jr(tau), Jr(tau) = Jl(-tau) [p. 10, eqs. 75-76]. Central differences at h = 1e-5 err by
    O(h^2) ~ 1e-10 times the third derivative, so 1e-8 is the bound."""
    grp = GROUPS[G]
    for tau in R.sample(G, 5, 3):
        X = grp.exp(tau)
        cols = []
        for i in range(grp.dim):
            e = np.zeros(grp.dim)
            e[i] = 1e-5
            cols.append((grp.log(grp.inv(X) @ grp.exp(tau + e)) - grp.log(grp.inv(X) @ grp.exp(tau - e))) / 2e-5)
        assert np.abs(np.stack(cols, -1) - grp.jr(tau)).max() < 1e-8
        assert np.abs(grp.jl(tau) - grp.Ad(X) @ grp.jr(tau)).max() < 1e-13 * np.abs(grp.jl(tau)).max() * 10
        assert np.array_equal(grp.jr(tau), grp.jl(-tau))
        d = 0.3 * R.sample(G, 1, 5)[0]
        assert R.rel(L.minus(grp, L.plus(grp, X, d), X), d) < 1e-13


@pytest.mark.parametrize("G", list(GROUPS))
def test_interpolation_follows_the_geodesic(G):
    """interp(X0, X0 Exp(xi), s) = X0 Exp(s xi) for every s, the reference computed with mpmath at 50 digits; the ends
    are X0 and X1."""
    grp = GROUPS[G]
    rng = np.random.default_rng(4)
    X0 = grp.exp(R.sample(G, 1, 8)[0])
    xi = R.sample(G, 1, 9)[0]
    xi[R.ROT[G]] *= 2.5 / max(np.linalg.norm(xi[R.ROT[G]]), 1e-300)     # a large rotation, below pi
    X1 = X0 @ R.exp(G, xi)
    s = np.r_[0.0, rng.uniform(0, 1, 6), 1.0]
    Xs = L.interp(grp, X0, X1, s)
    for k, sk in enumerate(s):
        ref = R._np(R._mp_mat(X0) * R.exp_mp(G, sk * xi))
        assert R.rel(Xs[k], ref) < 1e-13
    assert R.rel(Xs[0], X0) < 1e-15 and R.rel(Xs[-1], X1) < 1e-14


def test_the_reference_test_catches_what_it_must():
    """The check on cases with a known outcome (AUTHORING 'Before writing a check', rule 8):
    (a) every closed form used down to 0 (SERIES_BELOW = 0): the SE(3) Jacobian at 1e-6 rad loses ~1e-9 (D's eps/theta^4
    rounding, damped by the theta^2 it multiplies);
    (b) left and right Jacobians swapped: an O(theta) error;
    (c) the angle of log taken with arccos: near pi a rounding of cos(theta) moves theta by eps / sin(theta), ~1e-9 at
    pi - 1e-7 (near 0 the same error is harmless here, because sin(th) a / A(th) barely depends on th).
    Each must fail the 1e-13 bound by orders of magnitude, while the correct code passes on the same tangents."""
    tau = _at("SE(3)", 1e-6)
    good = R.errors(L, "SE(3)", tau)
    assert max(good.values()) <= 1e-13
    old = L.SERIES_BELOW
    try:
        L.SERIES_BELOW = 0.0
        assert R.errors(L, "SE(3)", tau)["jl"] > 1e-11                  # measured 8e-10: fails by 10^3 or more
    finally:
        L.SERIES_BELOW = old

    class Swapped:
        SE3 = L.SE3._replace(jl=L.SE3.jr, jr=L.SE3.jl)
    assert R.errors(Swapped, "SE(3)", _at("SE(3)", 0.5))["jl"] > 1e-2

    def log_arccos(Rm):                                  # the correct axis, the angle from arccos of the trace
        w = L.log_so3(Rm)
        return w / np.linalg.norm(w) * np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))

    class Acos:
        SO3 = L.SO3._replace(log=log_arccos)
    assert R.errors(Acos, "SO(3)", _at("SO(3)", np.pi - 1e-7))["log"] > 1e-11       # d(theta) = d(cos) / sin(theta)
    assert R.errors(L, "SO(3)", _at("SO(3)", np.pi - 1e-7))["log"] <= 1e-13


def test_SE23_is_SE3_twice():
    """Barfoot's statement that SE_2(3) works as SE(3) [@barfoot2026state, pdf p. 439], checked, not assumed:
    with nu = 0 its exp and Jacobian restrict to SE(3)'s, and the velocity column transforms like the position."""
    for xi in R.sample("SE(3)", 5, 12):
        x9 = np.r_[xi[:3], 0, 0, 0, xi[3:]]
        X = L.exp_se23(x9)
        assert np.array_equal(X[:3, :3], L.exp_se3(xi)[:3, :3]) and np.array_equal(X[:3, 3], L.exp_se3(xi)[:3, 3])
        idx = np.r_[0:3, 6:9]
        assert np.array_equal(L.jl_se23(x9)[np.ix_(idx, idx)], L.jl_se3(xi))


def test_log_is_not_a_projection():
    """log_so3 assumes an exact rotation (its stated precondition). The known answer is from scipy's Rotation, which
    projects onto SO(3) first: on R off SO(3) by a symmetric 1e-6, at a 2e-5 rad angle (chapter 22's D3 case, where
    EuRoC's T_BS is off by 7.4e-6), core.lie's answer moves by O(delta) relative (measured 5.3e-7), while on the
    projected matrix it agrees with scipy to rounding (2e-16). This is why spline.log_so3_batch stays scipy's."""
    from scipy.spatial.transform import Rotation
    w = 2e-5 * np.array([0.36, -0.48, 0.8])
    Rm = L.exp_so3(w) @ (np.eye(3) + 1e-6 * np.array([[1.0, 0.3, 0], [0.3, -0.5, 0.2], [0, 0.2, 0.4]]))
    ref = Rotation.from_matrix(Rm).as_rotvec()
    U, _, Vt = np.linalg.svd(Rm)
    assert np.linalg.norm(L.log_so3(U @ Vt) - ref) / np.linalg.norm(ref) < 1e-10
    assert np.linalg.norm(L.log_so3(Rm) - ref) / np.linalg.norm(ref) > 1e-7


def test_jac_act_refuses_planar_groups():
    with pytest.raises(ValueError):
        L.jac_act(L.SE2, np.eye(3), np.ones(2))
