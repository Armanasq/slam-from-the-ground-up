"""slamfoundry.exam against independent answers: a published hash, GTSAM's own residual, finite differences, and
trajectories moved by a known similarity."""
import numpy as np
import pytest

from slamfoundry import exam, lie


def test_digest_of_empty_object_is_the_sha256_of_braces():
    # sha256("{}"), from any sha256 tool: the canonical JSON of {} is "{}" and an empty salt adds nothing
    assert exam.digest({}, "") == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"


def test_open_key_refuses_a_changed_key(tmp_path):
    k = {"salt": "ab", "task1": {"x": 1}}
    (tmp_path / "k.json").write_text('{"salt": "ab", "task1": {"x": 2}}')
    with pytest.raises(ValueError):
        exam.open_key(tmp_path / "k.json", {"task1": exam.digest(k["task1"], "ab")})


def test_tum_quaternion_is_scalar_last(tmp_path):
    T = np.eye(4)[None].repeat(2, 0)
    T[1, :3, :3] = lie.SO3.exp(np.array([0, 0, np.pi / 2]))
    exam.write_tum(tmp_path / "t.txt", [0.0, 1.0], T)
    q = np.loadtxt(tmp_path / "t.txt")[1, 4:]
    assert np.allclose(q, [0, 0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-9)    # 90 deg about z: (x, y, z, w)
    t, T2 = exam.read_tum(tmp_path / "t.txt")
    assert np.allclose(T2, T, atol=1e-8)


def _edges(rng, n=6, m=9):
    i = rng.integers(0, n - 1, m); j = np.minimum(i + rng.integers(1, 3, m), n - 1)
    A = rng.normal(size=(m, 3, 3))
    return {"i": i, "j": j, "z": rng.normal(size=(m, 3)), "info": A @ A.transpose(0, 2, 1) + 3 * np.eye(3)}


def test_spec_residual_equals_gtsam_between_factor():
    gtsam = pytest.importorskip("gtsam")
    rng = np.random.default_rng(0)
    e, x = _edges(rng), rng.normal(size=(6, 3))
    r = exam.spec_residual(x, e)
    for k, (i, j, z) in enumerate(zip(e["i"], e["j"], e["z"])):
        f = gtsam.BetweenFactorPose2(0, 1, gtsam.Pose2(*z), gtsam.noiseModel.Unit.Create(3))
        v = gtsam.Values(); v.insert(0, gtsam.Pose2(*x[i])); v.insert(1, gtsam.Pose2(*x[j]))
        assert np.allclose(f.unwhitenedError(v), r[k], atol=1e-12)


def test_spec_jacobian_equals_central_differences():
    rng = np.random.default_rng(1)
    e, x = _edges(rng), rng.normal(size=(6, 3))
    L = np.linalg.cholesky(e["info"]).transpose(0, 2, 1)
    f = lambda z: np.einsum("mab,mb->ma", L, exam.spec_residual(np.vstack([x[:1], z.reshape(-1, 3)]), e)).ravel()
    z, h = x[1:].ravel(), 1e-6
    Jn = np.column_stack([(f(z + h * d) - f(z - h * d)) / (2 * h) for d in np.eye(len(z))])
    assert np.allclose(exam.spec_jacobian(x, e).toarray(), Jn, atol=1e-6)


def test_gauge_align_undoes_a_rigid_motion():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 3)); a = 0.7
    c, s = np.cos(a), np.sin(a)
    y = np.column_stack([x[:, :2] @ np.array([[c, s], [-s, c]]) + [3.0, -1.0], x[:, 2] + a])
    assert np.allclose(exam.gauge_align(y, x)[:, :2], x[:, :2], atol=1e-12)
    assert np.allclose(exam.wrap(exam.gauge_align(y, x)[:, 2] - x[:, 2]), 0, atol=1e-12)


def test_task1_reference_recovers_a_known_similarity_and_epoch():
    rng = np.random.default_rng(3)
    tg = np.arange(0, 20, 0.005) + 1000.0
    T = np.tile(np.eye(4), (len(tg), 1, 1)); T[:, :3, 3] = np.column_stack([np.sin(tg), np.cos(0.7 * tg), 0.1 * tg])
    k = np.arange(0, len(tg), 20)
    s, Rw = 0.4, lie.SO3.exp(rng.normal(size=3))
    E = T[k].copy(); E[:, :3, :3] = Rw @ T[k, :3, :3]; E[:, :3, 3] = s * T[k, :3, 3] @ Rw.T + 2.0
    r = exam.task1_reference(tg[k] - 1000.0, E, tg, T, 1000.0)
    assert abs(r["scale"] - 1 / s) < 1e-9 and r["ate_m"] < 1e-9 and r["pairs"] == len(k)


def test_task4_counts_and_pass_mark():
    lab = {"run_a": "texture", "run_b": "dropped", "run_c": "false_loop"}
    rows = exam.grade_task4({"run_a": "texture", "run_b": "dropped", "run_c": "dynamic"}, lab, {"need": 2})
    assert rows[-1]["yours"] == 2 and exam.passed(rows, 4)
    assert not exam.passed(exam.grade_task4({"run_a": "texture"}, lab, {"need": 2}), 4)
