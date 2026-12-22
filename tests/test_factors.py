"""slamkit.factors, design row 2.1. Known answers: central differences for every Jacobian at random and near-singular
points (<= 1e-6), GTSAM 4.2's own factor Jacobians (<= 1e-9), and a planted wrong Jacobian that the checker must catch."""
import gtsam
import numpy as np
import pytest
import lie_reference as ref
from slamkit import factors as fa, lie, opt
from slamkit.core import lie as cl

M = 200                                                          # instances per case
P = lie.GTSAM_PERM


def unit(rng, n=3):
    a = rng.normal(size=(M, n))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def rotations(G, angle, rng):
    """Tangents of G whose rotation part has the given angles (M,) about random axes, the rest N(0, 1) (scale 0.3)."""
    x = rng.normal(size=(M, G.dim))
    if G.name == "SE(2)":
        x[:, 2] = angle * rng.choice([-1, 1], M)
    else:
        x[:, 3:6] = angle[:, None] * unit(rng)
        x[:, 6:] *= 0.3
    return x


ANGLES = {"random": lambda r: r.uniform(0.1, 3.0, M), "small": lambda r: 10 ** r.uniform(-12, -6, M),
          "near pi": lambda r: np.pi - 10 ** r.uniform(-4, -2, M)}


def pose_cases(G, where, rng):
    """Prior, between and position factors whose residual rotation is of the given kind, and their values."""
    Xi, D = (G.exp(rotations(G, rng.uniform(0.1, 3.0, M), rng)) for _ in range(2))
    E = G.exp(rotations(G, ANGLES[where](rng), rng))               # the residual's group element
    Xj = Xi @ D
    noise = fa.Noise.sigmas(np.ones(G.dim))
    v = {"x": np.concatenate([Xi, Xj])}
    i, j = np.arange(M), np.arange(M, 2 * M)
    fs = [fa.Prior(G, "x", i, Xi @ G.inv(E), noise), fa.Between(G, "x", i, j, D @ G.inv(E), noise)]
    if G.name != "Sim(3)":
        k = 2 if G.name == "SE(2)" else 3
        fs.append(fa.Position(G, "x", i, rng.normal(size=(M, k)), fa.Noise.sigmas(np.ones(k))))
    return fs, v


@pytest.mark.parametrize("where", ANGLES)
@pytest.mark.parametrize("G", [cl.SE2, cl.SE3, cl.Sim3], ids=lambda G: G.name)
def test_pose_factors_against_central_differences(G, where):
    fs, v = pose_cases(G, where, np.random.default_rng([2100, G.dim]))
    for f in fs:
        e = fa.check_factor(f, v, {"x": G})
        print(f"{G.name} {where} {type(f).__name__}: {e:.1e}")
        assert e <= 1e-6, type(f).__name__


def test_the_checker_catches_a_wrong_jacobian():
    class Wrong(fa.Between):
        def error(self, Xi, Xj):
            r, (Ji, Jj) = super().error(Xi, Xj)
            Ji = Ji.copy(); Ji[:, 0, 5] *= 1 + 1e-4                # one entry of 72, wrong by 1e-4
            return r, [Ji, Jj]
    rng = np.random.default_rng(2101)
    fs, v = pose_cases(cl.SE3, "random", rng)
    b = fs[1]
    w = Wrong(cl.SE3, "x", b.keys[0][1], b.keys[1][1], cl.SE3.inv(b.Zinv), b.noise)
    assert fa.check_factor(b, v, {"x": cl.SE3}) <= 1e-6 < fa.check_factor(w, v, {"x": cl.SE3})


def gtsam_blocks(f, vals, dims):
    """Jacobian blocks of a GTSAM factor in its own key order (unit noise)."""
    A, _ = f.linearize(vals).jacobian()
    return np.split(A, np.cumsum(dims)[:-1], axis=1)


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("where", ANGLES)
def test_se3_factors_against_gtsam(where):
    """Stock GTSAM leaves Jr^-1 out (exact=False); a reference Jr^-1(r) puts it back (exact=True). For random angles
    that reference is GTSAM's Pose3.LogmapDerivative. At small angles and near pi GTSAM 4.2's is itself wrong by up to
    1e-9 and 6e-5 (tools/phase2_cause_2_1.py, against mpmath), above this bound, so there it is mpmath's."""
    rng = np.random.default_rng([2102, len(where)])
    fs, v = pose_cases(cl.SE3, where, rng)
    unit6, worst = gtsam.noiseModel.Unit.Create(6), dict(stock=0.0, exact=0.0, position=0.0)
    for f in fs[:2]:
        x = f.gather(v)
        r, J = f.error(*x)
        f.exact = False
        J0 = f.error(*x)[1]
        for m in range(M):
            vals, Z = gtsam.Values(), gtsam.Pose3(cl.inv_se3(f.Zinv[m]))
            for k in range(len(x)):
                vals.insert(k, gtsam.Pose3(x[k][m]))
            g = gtsam.PriorFactorPose3(0, Z, unit6) if len(x) == 1 else gtsam.BetweenFactorPose3(0, 1, Z, unit6)
            A = gtsam_blocks(g, vals, [6] * len(x))
            E = gtsam.Pose3(cl.exp_se3(r[m]))
            Ji = P.T @ gtsam.Pose3.LogmapDerivative(E) @ P if where == "random" else None
            if where != "random" and m % 10 == 0:                      # mpmath takes 50 ms
                Ji = ref.jacobians("SE(3)", r[m])["jr_inv"]
            for k in range(len(x)):
                a = P.T @ A[k] @ P
                worst["stock"] = max(worst["stock"], rel(J0[k][m], a))
                if Ji is not None:
                    worst["exact"] = max(worst["exact"], rel(J[k][m], Ji @ a))
    f, X = fs[2], v["x"][:M]
    for m in range(M):
        vals = gtsam.Values(); vals.insert(0, gtsam.Pose3(X[m]))
        g = gtsam.GPSFactor(0, f.z[m], gtsam.noiseModel.Unit.Create(3))
        worst["position"] = max(worst["position"], rel(f.error(X)[1][0][m], gtsam_blocks(g, vals, [6])[0] @ P))
    print(where, {k: f"{e:.1e}" for k, e in worst.items()})
    assert max(worst.values()) <= 1e-9


def test_sim3_between_at_scale_one_is_the_se3_factor():
    rng = np.random.default_rng(2103)
    fs, v = pose_cases(cl.SE3, "random", rng)
    b = fs[1]
    s = fa.Between(cl.Sim3, "x", b.keys[0][1], b.keys[1][1], cl.SE3.inv(b.Zinv), fa.Noise.sigmas(np.ones(7)))
    (r, J), (rs, Js) = b.error(*b.gather(v)), s.error(*s.gather(v))
    assert np.abs(rs[:, :6] - r).max() < 1e-12 and np.abs(rs[:, 6]).max() < 1e-12
    assert all(np.abs(a[:, :6, :6] - c).max() < 1e-11 for a, c in zip(Js, J))


def test_noise_forms_agree_and_reject_a_singular_covariance():
    rng = np.random.default_rng(2104)
    A = rng.normal(size=(5, 3, 3)); C = A @ np.swapaxes(A, 1, 2) + 0.1 * np.eye(3)
    r, J = rng.normal(size=(5, 3)), rng.normal(size=(5, 3, 6))
    want = np.array([x @ np.linalg.solve(c, x) for x, c in zip(r, C)])
    for n in (fa.Noise.cov(C), fa.Noise.info(np.linalg.inv(C))):
        assert np.allclose(np.sum(n.whiten(r) ** 2, 1), want, rtol=1e-10)
        W = n.whiten(J)
        assert np.allclose(np.swapaxes(W, 1, 2) @ W, np.swapaxes(J, 1, 2) @ np.linalg.solve(C, J), rtol=1e-9)
    s = rng.uniform(0.1, 2, (5, 3))
    D = fa.Noise.cov(np.array([np.diag(x**2) for x in s]))
    assert np.allclose(fa.Noise.sigmas(s).whiten(J), D.whiten(J)) and np.allclose(fa.Noise.sigmas(s).whiten(r), D.whiten(r))
    with pytest.raises(np.linalg.LinAlgError):
        fa.Noise.cov(np.diag([1.0, 1.0, 0.0]))


def test_linearize_is_whitened_and_the_kernel_belongs_to_the_factor():
    rng = np.random.default_rng(2105)
    fs, v = pose_cases(cl.SE3, "random", rng)
    b, s = fs[1], np.array([0.1] * 3 + [0.02] * 3)
    f = fa.Between(cl.SE3, "x", b.keys[0][1], b.keys[1][1], cl.SE3.inv(b.Zinv), fa.Noise.sigmas(s), opt.huber(1.345))
    r, J = f.linearize(v)
    raw, Jraw = b.error(*b.gather(v))
    assert np.allclose(r, raw / s) and np.allclose(J[0], Jraw[0] / s[:, None]) and np.array_equal(r, f.residual(v))
    assert f.kernel.name == "Huber(1.345)"
