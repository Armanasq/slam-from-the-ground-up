"""slamfoundry.compare: exact p-values counted by hand and by SciPy, verdicts on made-up systems, and files that are missing, short or on another clock."""
import json

import numpy as np
from scipy.spatial.transform import Rotation
import pytest
from scipy.stats import mannwhitneyu, wilcoxon
from slamfoundry import __main__ as program, compare, score
from slamfoundry.core.types import Trajectory
from slamfoundry.io import tum

X = np.arange(1.0, 6)


def test_p_by_hand():
    assert compare.p_value([X], [X]) == 1
    assert compare.p_value([X], [X + 10]) == pytest.approx(2 / 252)
    assert compare.p_value([X[:3]], [X[:3] + 10]) == pytest.approx(2 / 20)
    assert compare.p_value([X[:3]] * 2, [X[:3] + 10] * 2) == pytest.approx(2 / 400)      # two sequences: 20 x 20 shuffles
    for n, p in ((5, 0.0625), (6, 0.03125)):
        assert compare.p_value([[1.0 + k] for k in range(n)], [[3.0 + 4 * k + k * k] for k in range(n)]) == pytest.approx(p)


def test_p_by_scipy():
    rng = np.random.default_rng(0)
    for _ in range(40):
        a, b = rng.lognormal(size=rng.integers(2, 11)), rng.lognormal(0.5, size=rng.integers(2, 11))
        assert compare.p_value([a], [b]) == pytest.approx(mannwhitneyu(a, b, method="exact").pvalue, abs=1e-12)
        a, b = rng.lognormal(size=(2, rng.integers(3, 14)))
        assert compare.p_value(a[:, None], b[:, None]) == pytest.approx(wilcoxon(np.log(a / b), method="exact").pvalue, abs=1e-12)


def test_failed_runs_rank_last():
    assert compare.p_value([X], [np.full(5, np.inf)]) == pytest.approx(2 / 252)
    r = compare.judge({"s": X}, {"s": [np.inf] * 5})
    assert r.answer == "A" and np.isnan(r.ratio) and "median run failed" in r.why
    assert compare.judge({"s": [np.inf] * 5}, {"s": [np.inf] * 5}).p == 1
    assert compare.p_value([[1.0], [np.inf]] * 4, [[2.0], [np.inf]] * 4) == pytest.approx(2 / 16)       # both failed: that sequence says nothing


def test_verdicts():
    rng = np.random.default_rng(1)
    make = lambda scale: {s: scale * m * rng.lognormal(0, 0.1, 6) for s, m in (("one", 0.03), ("two", 0.2))}
    r = compare.judge(make(1), make(2), ("near", "far"))
    assert r.answer == "A" and 0.4 < r.ratio < 0.6 and "near is better" in str(r)
    assert compare.judge(make(2), make(1)).answer == "B"
    r = compare.judge(make(1), make(1.03))
    assert r.answer == "cannot tell" and "CANNOT TELL" in str(r) and 1 < r.detectable < 1.4 and "spread between runs" in r.why
    r = compare.judge({"s": X[:3]}, {"s": 100 * X[:3]})
    assert r.answer == "cannot tell" and "complete separation gives p = 0.1" in r.why and r.detectable == np.inf and 4 <= r.needed <= 6


def test_what_it_needs_is_enough():
    """With as many runs as it asks for, the difference is found about four times in five."""
    rng = np.random.default_rng(2)
    r = compare.judge({"s": np.exp(rng.normal(0, 0.3, 4))}, {"s": np.exp(rng.normal(0.35, 0.3, 4))})
    p = compare._Power([np.exp(rng.normal(0, 0.3, 200))], [np.exp(rng.normal(0, 0.3, 200))])
    n = p.needed(np.exp(0.35))
    found = np.mean([compare.p_value([np.exp(rng.normal(0, 0.3, n))], [np.exp(rng.normal(0.35, 0.3, n))]) <= 0.05 for _ in range(300)])
    assert r.answer in ("A", "cannot tell") and 0.7 < found < 0.92


def test_a_run_that_may_fail_shows_less():
    a = np.array([1.0, 1.1, 0.9, 1.05, 0.95])
    b = a.copy()
    b[0] = np.inf
    assert compare._Power([a], [b]).detectable() > compare._Power([a], [a]).detectable()


def test_bad_errors():
    for bad in ({"s": [1.0, np.nan]}, {"s": [-1.0]}, {"s": []}, {"other": [1.0]}, {}):
        with pytest.raises(ValueError):
            compare.judge({"s": [1.0]}, bad)


# ---------- files ----------

T0 = 1_700_000_000_000_000_000


def path(noise=0.0, seed=0, seconds=60, late=0.0):
    t = np.arange(0, seconds, 0.05)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, 3] = np.c_[10 * np.sin(0.2 * t), 5 * np.sin(0.4 * t), 0.1 * t] + np.random.default_rng(seed).normal(0, noise + 1e-12, (len(t), 3))
    return Trajectory(T0 + np.rint((t + late) * 1e9).astype(np.int64), T)


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "ref").mkdir()
    for s in ("one", "two"):
        tum.write_trajectory(tmp_path / "ref" / f"{s}.txt", path())
        for name, noise in (("good", 0.01), ("poor", 0.03)):
            d = tmp_path / "runs" / name / s
            d.mkdir(parents=True)
            for k in range(5):
                tum.write_trajectory(d / f"{k}.txt", path(noise * (1 + 0.05 * k), 10 * k + len(name + s)))
    return tmp_path


def call(folder, *more):
    return program.main(["compare", str(folder / "runs"), "--ref", str(folder / "ref"), *more])


def test_the_command(folder, capsys):
    assert call(folder) == 0
    out = capsys.readouterr().out
    assert "good is better" in out and "covers at least 100 %" in out and "positions of the reference not checked" in out and "one, two" not in out and "one: the clock of the reference is not checked" in out


def test_stamps_in_nanoseconds_and_runs_in_folders(folder, capsys):
    f = folder / "runs" / "good" / "one" / "0.txt"
    lines = [l.split() for l in f.read_text().splitlines()[1:]]
    f.unlink()
    f = folder / "runs" / "good" / "one" / "0" / "f_traj.txt"
    f.parent.mkdir()
    f.write_text("\n".join(" ".join([l[0].replace(".", "") + ".000000", *l[1:]]) for l in lines))
    assert call(folder) == 0 and "failed" not in capsys.readouterr().out


def test_nothing_is_dropped_in_silence(folder, capsys):
    d = folder / "runs" / "good" / "one"
    (d / "0.txt").write_text("")
    tum.write_trajectory(d / "1.txt", path(0.01, 1, seconds=30))                         # stops half way
    tum.write_trajectory(d / "2.txt", path(0.01, 1, late=5000))                          # another clock
    (d / "3.txt").write_text("not a trajectory\n")
    (d / "4.txt").unlink()
    (d / "4").mkdir()                                                                   # a run without its file
    assert call(folder) == 3
    out = capsys.readouterr().out
    assert "0 of 5 runs" in out and out.count("counts as failed") == 5 and out.count("cannot be read") == 2
    assert "covers 50.0 %" in out and "5000" in out


def test_a_verdict_has_to_survive_the_clock(tmp_path, capsys):
    """One system's stamps are 30 ms late and it is the more accurate one; with the reference moved by as much the order turns round."""
    ref, rng = {"s": path()}, np.random.default_rng(3)
    late = {"s": [path(0.004 * (1 + 0.05 * k), k, late=0.03) for k in range(6)]}
    prompt = {"s": [path(0.02 * (1 + 0.05 * k), 20 + k) for k in range(6)]}
    r = compare.compare(late, prompt, ref, max_dt=0.05)
    assert r.answer == "B"
    r = compare.compare(late, prompt, ref, max_dt=0.05, clock=0.03)
    assert r.answer == "cannot tell" and "reference's clock 30 ms" in r.why


def turning(noise=0.0, seed=0, late=0.0, seconds=60):
    """The path of `path`, with turns by which a clock can be found."""
    run = path(noise, seed, seconds, late)
    t = np.arange(len(run)) * 0.05
    T = run.T.copy()
    T[:, :3, :3] = Rotation.from_rotvec(np.c_[0.3 * np.sin(1.1 * t), 0.4 * np.sin(0.7 * t + 1), 1.0 * np.sin(0.5 * t)]
                                            + np.random.default_rng(seed + 99).normal(0, 1e-4, (len(t), 3))).as_matrix()
    return Trajectory(run.stamps, T)


def runs(noise, seed, late=0.0):
    return {"s": [turning(noise * (1 + 0.05 * k), seed + k, late) for k in range(6)]}


def test_the_clock_that_both_systems_give_the_reference():
    """All stamps of the reference are 30 ms late: both systems say so. Then one system's stamps are early: that is not the reference's fault."""
    ref = {"s": turning(late=0.03)}
    off, notes = compare._clocks(ref, runs(0.004, 0), runs(0.02, 20), ("A", "B"))
    assert abs(off["s"] - 0.03) < 0.001 and "both systems" in notes[0] and "30.0 ms too late" in notes[0]
    off, notes = compare._clocks({"s": turning()}, runs(0.004, 0, late=-0.03), runs(0.02, 20), ("A", "B"))
    assert not off and "30.0 ms apart" in notes[0] and "not of the reference" in notes[0]
    off, notes = compare._clocks({"s": turning(late=0.03)}, runs(0.004, 0, late=-0.01), runs(0.02, 20), ("A", "B"))         # both: 30 ms are shared, 10 are A's
    assert abs(off["s"] - 0.03) < 0.001 and "10.0 ms apart" in notes[0] and "30.0 ms too late" in notes[1]
    assert compare._clocks({"s": turning()}, runs(0.004, 0), runs(0.02, 20), ("A", "B")) == ({}, [])


def test_a_verdict_has_to_survive_the_clock_that_the_runs_give():
    """The reference is 30 ms late and has a pose every 50 ms, so B is scored against the poses next to the right ones. A's stamps are 8 ms late as well: 22 ms
    are left, less than half a step, A is scored against the right poses and seems better, with an error of its own that is larger. With the clock set
    right B is better: the verdict is withdrawn, and the report says why."""
    ref, A, B = {"s": turning(late=0.03)}, runs(0.01, 0, late=0.008), runs(0.002, 20)
    raw = compare.judge(*({"s": [compare.score(ref["s"], x, max_dt=0.05)[0] for x in X["s"]]} for X in (A, B)))
    assert raw.answer == "A"
    r = compare.compare(A, B, ref, ("first", "second"), max_dt=0.05)
    assert r.answer == "cannot tell" and r.needed is None and "clock set right the answer would be second" in r.why
    assert any("ms too late" in n for n in r.notes) and "CANNOT TELL" in str(r)


def test_lines_that_repeat_the_last_pose(folder, capsys):
    """ORB-SLAM3 writes its last pose again for each frame after tracking was lost. The run is read, and the answer says so."""
    f = folder / "runs" / "good" / "one" / "0.txt"
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines + lines[-1:] * 7))
    assert call(folder) == 0
    out = capsys.readouterr().out
    assert "7 of 1207 lines repeat" in out and "failed" not in out and "cannot be read" not in out
    f.write_text("\n".join(lines + [lines[-1].replace(" 1.0", " -1.0")]))                         # another pose at the same stamp is no repetition
    assert call(folder) in (0, 3) and "cannot be read" in capsys.readouterr().out


def test_nanoseconds_that_begin_at_zero(tmp_path):
    """KITTI's times as ORB-SLAM3 writes them: 0, 103735900, ..."""
    f = tmp_path / "f.txt"
    f.write_text("\n".join(f"{t}.000000 {k} 0 0 0 0 0 1" for k, t in enumerate((0, 103735900, 207338100))))
    assert program.read(f).stamps.tolist() == [0, 103735900, 207338100]
    f.write_text("\n".join(f"{t} {k} 0 0 0 0 0 1" for k, t in enumerate(("0.0", "0.1037359", "0.2073381"))))
    assert program.read(f).stamps.tolist() == [0, 103735900, 207338100]


def test_mistakes_in_the_call(folder, capsys):
    (folder / "runs" / "third" / "one").mkdir(parents=True)
    for more, text in (((), "choose two"), (("--systems", "good", "none"), "no folder")):
        with pytest.raises(SystemExit) as e:
            call(folder, *more)
        assert e.value.code == 2 and text in capsys.readouterr().err
    (folder / "ref" / "two.txt").unlink()
    with pytest.raises(SystemExit):
        call(folder, "--systems", "good", "poor")
    assert "no two.txt" in capsys.readouterr().err


# ---------- copies of one run ----------

def test_ten_copies_count_as_one_run():
    """A deterministic system run ten times has been run once: compare says with ten copies what it says with one."""
    ref = {s: path() for s in ("s", "t")}
    for seqs in (("s",), ("s", "t")):
        one, ten = (compare.compare({s: [path(0.01, 1)] * n for s in seqs}, {s: [path(0.03, 2)] * n for s in seqs},
                                    {s: ref[s] for s in seqs}) for n in (1, 10))
        assert ten.p == one.p and ten.answer == one.answer == "cannot tell" and ten.needed == one.needed
        assert ten.copies and not one.copies and sum("one trajectory to the last bit" in x for x in ten.notes) == 2 * len(seqs)


def test_copies_against_a_system_that_varies():
    """By hand: one run against ten distinct ones that are all worse is the smallest of eleven ranks, p = 2 / 11."""
    many = [path(0.03 * (1 + 0.02 * k), 100 + k) for k in range(10)]
    for n in (1, 10):
        r = compare.compare({"s": [path(0.01, 1)] * n}, {"s": many}, {"s": path()})
        assert r.p == pytest.approx(2 / 11) and r.answer == "cannot tell" and r.copies == (n > 1)
    assert r.needed is None and "add nothing" in str(r)


def test_failures_that_repeat():
    """A run that stops half way, ten times over, has failed once; so have ten runs without a trajectory beside a system that
    repeats itself. Beside a system that varies they are ten failures."""
    ref, good, short = {"s": path()}, path(0.01, 1), path(0.03, 2, seconds=30)
    for failed in (short, None):
        one, ten = (compare.compare({"s": [good] * n}, {"s": [failed] * n}, ref) for n in (1, 10))
        assert ten.p == one.p == 1 and ten.copies
    many = [path(0.01, k) for k in range(4)]
    r = compare.compare({"s": many}, {"s": [None] * 4}, ref)
    assert r.p == pytest.approx(2 / 70) and r.answer == "A" and not r.copies


def test_equal_numbers_are_runs_and_are_noted():
    r = compare.judge({"s": [2.0] * 5}, {"s": X + 2}, ("twice", "more"))
    assert r.p == pytest.approx(2 / 252) and not r.copies
    assert [n for n in r.notes if "one error to the last digit" in n] == [r.notes[0]] and r.notes[0].startswith("twice, s")
    assert not compare.judge({"s": X}, {"s": [np.inf] * 5}).notes


# ---------- what the sequences were used for ----------

def test_a_verdict_says_what_it_rests_on(folder, capsys):
    reg = folder / "registry.csv"
    reg.write_text("sequence,use,by,date,note\none,development,AB,2026-01-02,thresholds\ntwo,held-out,CD,2026-03-04,\n")
    assert call(folder) == 0
    plain = capsys.readouterr().out
    assert call(folder, "--registry", str(reg)) == 0
    out = capsys.readouterr().out
    assert "registry" not in plain and [l for l in out.splitlines() if "registry" not in l] == plain.splitlines()
    assert "the verdict rests on data used for development (by the registry): one (1 of 2 sequences)" in out
    r = compare.judge({"two": X, "three": X}, {"two": X, "three": X}, registry=reg)          # one unknown: nothing can be said of all
    assert r.notes[-2:] == ["held out from development, by the registry: two (opened by CD)",
                            "not in the registry, so nothing is known of its use: three"]
    d = {"two": X}
    assert compare.judge(d, d, registry=reg).notes[-2] == "the comparison uses no data used for development, by the registry"
    for bad in ("sequence,use\none,develpment\n", "name,use\none,development\n", "sequence,use\n,development\n"):
        reg.write_text(bad)
        with pytest.raises(ValueError):
            compare.judge(d, d, registry=reg)
        with pytest.raises(SystemExit) as e:
            call(folder, "--registry", str(reg))
        assert e.value.code == 2


def test_the_command_writes_json(folder, capsys):
    assert call(folder, "--json", str(folder / "v.json")) == 0
    doc = json.loads((folder / "v.json").read_text())
    assert doc["answer"] == "A" and doc["names"] == ["good", "poor"] and 0 < doc["p"] <= 0.05 and len(doc["errors"][0]["one"]) == 5
    assert len(doc["runs"]) == 20 and doc["runs"][0]["system"] == "good" and doc["runs"][0]["losses"]["count"] == 0


def test_from_one_sequence_it_does_not_say_how_many_are_needed():
    """One ratio has no spread, so there is no number to give. It once said that more than 50 would be needed, and six alike give a verdict."""
    one = str(compare.judge({"a": [1.0]}, {"a": [1.5]}))
    assert "cannot be told" in one and "more than" not in one and "six sequences" in one
    assert compare.judge({s: [1.0] for s in "abcdef"}, {s: [1.5] for s in "abcdef"}).answer == "A"


def test_runs_of_unequal_density_are_flagged_in_the_verdict():
    """One system's runs hold every other pose: the errors of the two are not of the same moments, and the verdict says so."""
    ref = {"s": path()}
    A = {"s": [path(0.004 * (1 + 0.05 * k), k) for k in range(5)]}
    B = {"s": [path(0.02 * (1 + 0.05 * k), 20 + k) for k in range(5)]}
    r = compare.compare(A, B, ref, ("near", "far"))
    assert r.answer == "A" and not r.uneven and "same moments" not in str(r)
    half = compare.compare({"s": [x[::2] for x in A["s"]]}, B, ref, ("near", "far"))
    assert half.answer == "A" and half.uneven and "not scored at the same moments" in str(half)
    assert any(n.startswith("s: unequal density: near on 600 and far on 1200") for n in half.notes)
    one = compare.compare({"s": [*A["s"][:4], A["s"][4][::2]]}, B, ref, ("near", "far"))      # one run of five is enough
    assert one.uneven and any("near on 600 to 1200" in n for n in one.notes)


def attitude(run, *rotvec):
    """run with every pose turned by rotvec in its own frame: the positions stay."""
    T = run.T.copy()
    T[:, :3, :3] = T[:, :3, :3] @ Rotation.from_rotvec(rotvec).as_matrix()
    return Trajectory(run.stamps, T)


def test_a_verdict_names_the_error_and_attitudes_that_are_wrong_do_not_pass(folder, capsys):
    """A has the better positions and every attitude turned by 180 deg. On positions A wins and the verdict says that its attitudes are far off; asked
    for the attitudes, B wins. By hand: B's attitudes are off by 2 deg, and the alignment
    of its noisy positions adds under 0.02 deg."""
    ref = {"s": path()}
    A = {"s": [attitude(path(0.004 * (1 + 0.05 * k), k), 0, 0, np.pi) for k in range(5)]}
    B = {"s": [attitude(path(0.02 * (1 + 0.05 * k), 20 + k), np.radians(2), 0, 0) for k in range(5)]}
    r = compare.compare(A, B, ref, ("near", "far"))
    assert r.answer == "A" and r.what == "ate_m" and r.turned == ("near",)
    assert "compared    ATE translation, m" in str(r) and "attitudes of near are far off" in str(r) and any("180 deg" in n for n in r.notes)
    r = compare.compare(A, B, ref, ("near", "far"), error="ate_deg")
    assert r.answer == "B" and r.errors[1]["s"] == pytest.approx([2] * 5, abs=0.02) and r.errors[0]["s"] == pytest.approx([180] * 5, abs=0.02)
    said = str(score.score(ref["s"], A["s"][0]))
    assert "WARNING the attitudes are 180 deg" in said and "WARNING" not in str(score.score(ref["s"], B["s"][0]))
    with pytest.raises(ValueError, match="none of ate_m"):
        compare.compare(A, B, ref, error="ate")
    with pytest.raises(ValueError, match="shortest segment"):                    # 30 s of this path are under 100 m
        compare.compare(A, B, {"s": path(seconds=30)}, error="kitti_percent")
    for e in ("ate_m", "ate_deg", "rpe_m", "rpe_deg"):                           # the numbers are score's
        assert compare.score(ref["s"], B["s"][0], error=e)[0] == pytest.approx(score.score(ref["s"], B["s"][0]).errors[e]["rmse"], rel=1e-12)
    assert call(folder, "--error", "rpe_m") == 0
    assert "compared    RPE translation over 1 frame" in capsys.readouterr().out


def test_a_verdict_from_one_sequence_says_it_is_on_that_recording():
    worse, better = [2.0, 2.1, 2.2, 2.3, 2.4], [1.0, 1.1, 1.2, 1.3, 1.4]
    assert "near is better on this recording" in str(compare.judge({"s": worse}, {"s": better}, ("far", "near")))
    assert "CANNOT TELL on this recording" in str(compare.judge({"s": [1.0, 1.2, 1.4]}, {"s": [1.1, 1.3, 1.5]}))
    two = str(compare.judge({"s": worse, "t": worse}, {"s": better, "t": better}, ("far", "near")))
    assert "near is better on these data" in two and "recording" not in two

