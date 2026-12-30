"""A correction of the map is a transaction: what graph.refusal and system.loop_refusal let through, and that a refused or failed
correction leaves the map as it was, bit for bit."""
import pickle
from contextlib import nullcontext

import numpy as np
import pytest
from slamfoundry import graph, lie, opt, system
from slamfoundry.pose import make_T
from test_system import IM, _room, _second_map, chain, drive      # noqa: F401  (drive is a fixture)


def report(**kw):
    r = opt.SolveReport(cost=[2.0, 1.0], stop="step", converged=True)
    for k, v in kw.items():
        r[k] = v
    return r


def bad_pose(what):
    X = chain([0, 1, 2])
    X[1, :3, :3] = what
    return X


@pytest.mark.parametrize("why, X, rep, noise", [
    ("not finite", bad_pose(np.full((3, 3), np.nan)), report(), {}),
    ("not finite", chain([0, 1, 2]), report(cost=[2.0, np.nan]), {}),
    ("not rigid", bad_pose(1.001 * np.eye(3)), report(), {}),
    ("not rigid", bad_pose(np.diag([1.0, 1.0, -1.0])), report(), {}),
    ("higher cost", chain([0, 1, 2]), report(cost=[1.0, 2.0]), {}),
    ("without arriving (damping)", chain([0, 1, 2]), report(stop="damping", converged=False), {}),
    ("without arriving (singular)", chain([0, 1, 2]), report(stop="singular", converged=False), {}),
    ("the loop itself", chain([0, 1, 2]), report(), dict(loops=[1.5])),
    ("the loop itself", chain([0, 1, 2]), report(), dict(loops=[np.nan])),
    ("another edge", chain([0, 1, 2]), report(), dict(edges=[0.2, 1.5])),
    ("the correction", chain([0, 1, 2]), report(), dict(correction=[1.5]))])
def test_each_condition_refuses_on_its_own(why, X, rep, noise):
    assert graph.refusal(chain([0, 1, 2]), report(), loops=[1.0], edges=[0.0, 1.0], correction=[1.0]) == ""
    assert why in graph.refusal(X, rep, **noise)


def test_an_iteration_limit_alone_does_not_refuse():
    assert graph.refusal(chain([0, 1]), report(stop="max_iter", converged=False)) == ""


def loop_on(Twc, x, iters=20):
    """A loop from the last keyframe to the first that puts the last at x, and the graph's answer."""
    n = len(Twc)
    edges = [(i, i + 1) for i in range(n - 1)]
    T = make_T(np.eye(3), [x, 0.0, 0.0])
    loops = [(0, n - 1, system.inv_T(Twc[0]) @ T)]
    X, h = system.correct_loop(Twc, Twc, edges, loops, 0, [], T, n - 1, iters)
    return X, h, edges, loops


def test_the_noise_model_names_what_is_wrong():
    Twc = chain([0, 10, 20, 30])                        # depth 10: a measurement is good to 1 m, 10 m of way add 0.5 m
    X, h, edges, loops = loop_on(Twc, 28.0)             # 2 m over 30 m of way
    assert system.loop_refusal(Twc, X, h, edges, loops, True, 10.0) == ""
    assert "the loop itself" in system.loop_refusal(Twc, Twc, report(), edges, loops, True, 10.0)       # the solver did nothing
    bent = X.copy()
    bent[1, 0, 3] += 3.0                                # both ends where the loop wants them, keyframe 1 thrown off
    assert "another edge" in system.loop_refusal(Twc, bent, report(), edges, loops, True, 10.0)


def test_more_than_the_odometry_can_have_drifted():
    # 200 keyframes over 10 m of way and a loop 4 m off: 2 cm on each edge and the loop satisfied, so only the way tells.
    # Allowed: 0.1 x 10 m of depth + 5 % of 10 m = 1.5 m.
    Twc = chain(np.linspace(0, 10, 201))
    X, h, edges, loops = loop_on(Twc, 14.0)
    assert "the correction" in system.loop_refusal(Twc, X, h, edges, loops, True, 10.0)
    assert system.loop_refusal(Twc, X, h, edges, loops, False, 10.0) == ""             # two pieces: there is no way round
    assert system.loop_refusal(Twc, X, h, edges, loops, True, 10.0, drift=(0.5, 0.05)) == ""
    assert system.loop_refusal(Twc, X, h, edges, loops, True, 10.0, loop_agree=np.inf) == ""


def test_a_turn_of_half_a_circle_is_refused():
    Twc = chain(np.linspace(0, 100, 201))
    T = make_T(lie.exp_so3([0, 0, np.pi - 1e-3]), [100.0, 0, 0])
    edges, loops = [(i, i + 1) for i in range(200)], [(0, 200, system.inv_T(Twc[0]) @ T)]
    X, h = system.correct_loop(Twc, Twc, edges, loops, 0, [], T, 200)
    assert system.loop_refusal(Twc, X, h, edges, loops, True, 10.0)


def five():
    """Keyframes at 0, 10, 15, 20 and 30 m, the third culled, and one point each 4 m in front."""
    said = []
    s = system.KeyframeSLAM(np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]), 0.5, None, log=said.append)
    for k, x in enumerate([0.0, 10.0, 15.0, 20.0, 30.0]):
        s.kfT.append(make_T(np.eye(3), [-x, 0, 0]))
        s.M.add(np.array([[x + 1.0, 0, 4.0]]), np.zeros((1, 32), np.uint8), k + 1)
        s.ob.add(k, np.array([k]), np.array([[445.0, 240.0, 382.5]]), np.ones(1))
        s.n_kf = k + 1
    s.parent, s.culled, s.kf_frame = [-1, 0, 1, 1, 3], [False, False, True, False, False], list(range(5))
    s.T_pc[2] = (1, make_T(np.eye(3), [5.0, 0, 0]))
    s.ob.good[2] = False
    s.alive, s.ref, s.rel, s.i = np.ones(5, bool), list(range(5)), [np.eye(4)] * 5, 5
    s.st = dict(inliers=[100] * 5, keyframe=[True] * 5, lost=[False] * 5, reloc=[False] * 5)
    return s, said


def whole(s):
    """Every byte of the map and its state; events are where a refusal is written."""
    d = {k: v for k, v in vars(s).items() if k not in ("log", "events")}
    d["M"], d["ob"] = vars(s.M), vars(s.ob)
    return pickle.dumps(d)


def refused(s, said, why):
    e = s.events[-1]
    assert e["count"] == -2 and why in e["why"], e
    assert why in said[-1] and why in s.health().why and s.health().state == "ok"


def at(x):
    return make_T(np.eye(3), [-x, 0, 0])


def test_a_right_loop_is_applied_and_a_wrong_one_leaves_the_map_as_it_was():
    s, said = five()
    before = whole(s)
    why = s.close(4, 0, at(22.0), 100)                  # 8 m off: 2 m on every edge, with the scene at 4 m
    assert "the loop itself" in why and whole(s) == before
    refused(s, said, "the loop itself")
    assert s.close(4, 0, at(28.0), 100) == "" and np.allclose(s.kf_pose_wc(4)[0, 3], 28.5)
    assert s.events[-1]["count"] == -1 and len(s.loops) == 1 and s.health().why == ""


def raises(*a, **k):
    raise RuntimeError("injected")


def nans(real):
    def solve(*a, **k):
        X, h = real(*a, **k)
        X[3, 0, 3] = np.nan
        return X, h
    return solve


def singular(monkeypatch):
    def no(*a):
        raise np.linalg.LinAlgError("injected: singular")
    monkeypatch.setattr(opt, "_solve", no)


@pytest.mark.parametrize("why, warns, break_it", [
    ("RuntimeError: injected", True, lambda m: m.setattr(system, "correct_loop", raises)),
    ("RuntimeError: injected", True, lambda m: m.setattr(system.KeyframeSLAM, "_anchor", raises)),       # after the solve
    ("not finite", False, lambda m: m.setattr(system, "correct_loop", nans(system.correct_loop))),
    ("without arriving (singular)", False, singular)])
def test_a_failure_in_the_middle_leaves_the_map_as_it_was(monkeypatch, why, warns, break_it):
    s, said = five()
    before = whole(s)
    break_it(monkeypatch)
    with pytest.warns(RuntimeWarning) if warns else nullcontext():
        assert why in s.close(4, 0, at(28.0), 100)
    monkeypatch.undo()
    assert whole(s) == before
    refused(s, said, why)


def test_a_stopped_solve_is_refused():
    s, said = five()
    s.cfg = s.cfg._replace(eg_iters=0)                  # not one step: the limit does not refuse, the bent edge at the end does
    before = whole(s)
    assert "another edge" in s.close(4, 0, at(28.0), 100) and whole(s) == before


@pytest.mark.parametrize("call", [1, 2])                # join corrects twice: the best hit first, then all of them
@pytest.mark.parametrize("fault", [raises, "nan"])
def test_a_join_that_fails_half_way_changes_nothing(drive, monkeypatch, call, fault):      # noqa: F811
    s, see, path = drive
    o = _second_map(s, see, _room()[0], make_T(lie.exp_so3(np.r_[0.02, 0.05, -0.03]), [0.4, -0.2, 0.3]), path[:8])
    real, n = system.correct_loop, []

    def solve(*a, **k):
        n.append(1)
        return (real if len(n) != call else nans(real) if fault == "nan" else fault)(*a, **k)

    before, theirs = whole(s), whole(o)
    monkeypatch.setattr(system, "correct_loop", solve)
    said = []
    s.log = said.append
    with nullcontext() if fault == "nan" else pytest.warns(RuntimeWarning):
        assert s.join(o) == 0
    assert len(n) == call and whole(s) == before and whole(o) == theirs
    refused(s, said, "not finite" if fault == "nan" else "injected")
    monkeypatch.undo()


def slipped(n=40, at_=20, turn=25.0, shift=1.5):
    """A drive to and fro on 20 m of road whose tracker slipped at one keyframe: (poses it believes, right poses), the scene at 4 m."""
    x = np.r_[np.linspace(0, 20, n // 2), np.linspace(20, 0, n - n // 2)]
    right = chain(x)
    D = make_T(lie.exp_so3([0, np.radians(turn), 0]), [0, 0, shift])
    return np.array([T if k < at_ else right[at_] @ D @ system.inv_T(right[at_]) @ T for k, T in enumerate(right)]), right


def seen(right, i, j, off=None):
    return i, j, system.inv_T(right[i]) @ right[j] @ (np.eye(4) if off is None else off)


def test_two_loops_agree_only_about_a_slip_of_the_odometry():
    Twc, right = slipped()
    one, two = seen(right, 10, 29), seen(right, 4, 35)
    assert system.loops_agree(Twc, one, two, 4.0) and system.loops_agree(Twc, two, one, 4.0)
    assert not system.loops_agree(right, one, two, 4.0)                       # nothing has slipped, so there is nothing to agree on
    for off in (make_T(np.eye(3), [3.0, 0, 0]), make_T(lie.exp_so3([0, 0, 0.6]), [0, 0, 0])):
        assert not system.loops_agree(Twc, one, seen(right, 4, 35, off), 4.0) and not system.loops_agree(Twc, seen(right, 10, 29, off), two, 4.0)
    assert not system.loops_agree(Twc, one, two, 4.0, loop_agree=np.inf)


def drifted():
    """The map of slipped() as a KeyframeSLAM, before any loop."""
    said, (Twc, right) = [], slipped()
    s = system.KeyframeSLAM(np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]), 0.5, None, log=said.append)
    n = len(Twc)
    for k, T in enumerate(Twc):
        s.kfT.append(system.inv_T(T))
        s.M.add((T @ [1.0, 0, 4.0, 1])[None, :3], np.zeros((1, 32), np.uint8), k + 1)
        s.ob.add(k, np.array([k]), np.array([[445.0, 240.0, 382.5]]), np.ones(1))
    s.n_kf, s.i, s.T_cw = n, n, s.kfT[-1]
    s.parent, s.culled, s.kf_frame = [-1, *range(n - 1)], [False] * n, list(range(n))
    s.alive, s.ref, s.rel = np.ones(n, bool), list(range(n)), [np.eye(4)] * n
    s.st = dict(inliers=[100] * n, keyframe=[True] * n, lost=[False] * n, reloc=[False] * n)
    return s, said, right


def close(s, right, l, k, off=None):
    _, _, Z = seen(right, l, k, off)
    return s.close(k, l, system.inv_T(s.kf_pose_wc(l) @ Z), 100)


def test_a_second_loop_bears_out_one_that_was_refused_for_its_size():
    s, said, right = drifted()
    before = whole(s)
    assert "the correction" in close(s, right, 10, 29) and len(s.held) == 1 and not s.loops
    assert s.events[-1]["count"] == -2 and "the correction" in s.events[-1]["why"] and "the correction" in said[-1]
    held, s.held = s.held, []
    assert whole(s) == before                                                 # the loop is kept, the map is as it was
    s.held = held
    assert close(s, right, 4, 35) == "" and len(s.loops) == 2 and s.held == []
    end = system.inv_T(s.kf_pose_wc(0)) @ s.kf_pose_wc(39)
    assert np.linalg.norm(end[:3, 3] - right[39, :3, 3]) < 0.5                # it was 1.5 m and 25 deg off


def test_a_wrong_loop_finds_no_witness():
    s, _, right = drifted()
    wrong = make_T(lie.exp_so3([0, 0, 1.0]), [2.0, 0, 0])
    assert "the correction" in close(s, right, 10, 29, wrong) and "the correction" in close(s, right, 4, 35)
    assert len(s.held) == 2 and not s.loops
    assert close(s, right, 12, 27) == "" and len(s.loops) == 2                # a third agrees with the right one of the two
    assert all(np.linalg.norm(Z[:3, 3] - seen(right, i, j)[2][:3, 3]) < 1e-9 for i, j, Z in s.loops)


def test_the_same_two_places_again_are_no_second_witness(monkeypatch):
    s, _, right = drifted()
    assert "the correction" in close(s, right, 10, 29)
    n = len(s.kfT)
    monkeypatch.setattr(system, "covisibility", lambda *a: system.sp.csr_matrix(np.full((n, n), s.cfg.theta_conn)))
    assert "the correction" in close(s, right, 9, 30) and not s.loops
