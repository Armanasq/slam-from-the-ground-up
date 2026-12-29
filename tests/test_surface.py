"""The migration guard for version 2 of slamfoundry (design C.4, rule 1): every name a chapter uses must stay importable, of the same
kind and call signature, with the same constant values, and every Lie-group function chapters call (slamfoundry.lie and the per-module copies,
some now aliases of slamfoundry.core.lie) must return what it returned before, bit for bit.

The reference is frozen, not recomputed: tests/surface.json and tests/surface_golden.npz were written by
tools/freeze_surface.py from a `git archive` copy of commit 7569351 (version 1, under the former name slamkit; the folder equals eff743c's), so they cannot drift with the code
they guard. Known answers: the reference code's own outputs on inputs that cross every branch point of the old code.
"""
import importlib, importlib.util, inspect, json, os, pathlib
import numpy as np
import pytest
import slamfoundry

HERE = pathlib.Path(__file__).parent
FROZEN = json.loads((HERE / "surface.json").read_text())
GOLD = np.load(HERE / "surface_golden.npz")
spec = importlib.util.spec_from_file_location("freeze_surface", HERE.parent / "tools/freeze_surface.py")
freeze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(freeze)

# Every output must be bit-for-bit what slamfoundry 1 returned (design C.4 rule 3: a changed number is a failure). A rounding
# tolerance is not allowed here: on 2026-12-21 a 1e-14 tolerance let spline.log_so3_batch become core.lie.log_so3, which
# does not project onto SO(3), and chapter 22's check D3 went from 2.8e-9 to 4.6e-6 rad/s (a failure).
def test_surface_size_is_the_design_count():
    assert len(FROZEN["names"]) == 535 and not FROZEN["absent"]


# Optional settings added since the freeze, last and with a default, so that every old call still means the same. Each is
# named here with its exact text; any other change of a signature still fails.
ADDED = {
    "solve.solve": ", sparse=None",                                          # 2026-12-29, as ba.solve
    "ba.solve": ", sparse=None, pcg=None",                                   # 2026-12-29, the reduced camera matrix dense, block-sparse or not formed
    "lio.LIO": ", min_share=0.49, T_IMU_LIDAR=None, imu_range=None, src_central=False, Q_dt=None",                                               # 2026-12-25, 2026-12-28, 2026-12-29
    "lio.Odometry": ", min_share=0.49, covariance=False, hold_weak=False, src_central=False",        # 2026-12-25, 2026-12-29
    "system.Settings": ", descriptor_policy: str = 'representative', keep_velocity: bool = False, eg_depth: float | None = None, loop_agree: float = 0.1, "
                       "grace: int = 5, min_seed: int = 100, drift: tuple = (0.05, 0.05), rematch: bool = False",   # 2026-12-29 (drift, rematch); 2026-12-28 (after a loss); 2026-12-22 (B0r), 2026-12-23 (ch 17)
    "system.pose_graph": ", depth=1.0",                                      # 2026-12-25, metres that weigh one radian
    "system.correct_loop": ", depth=1.0",
    "system.KeyframeSLAM": ", descriptor_policy='representative', keep_velocity=False, eg_depth=None, loop_agree=0.1, grace=5, min_seed=100, drift=(0.05, 0.05), rematch=False",
    "system.run": ", descriptor_policy='representative', keep_velocity=False, eg_depth=None, loop_agree=0.1, grace=5, min_seed=100, drift=(0.05, 0.05), rematch=False",
    "vo.track": ", rematch=False",                                            # 2026-12-29, match again from the pose found
    "graph.read_g2o": ", rot_info='log'",                                    # 2026-12-22, g2o's own convention
    "vio.run_loose": ", cov=False",                                          # 2026-12-25, the covariance of every pose
    "vio.Window": ", fej=None",                                              # 2026-12-28, first estimates: on with an IMU, off without
    "vio.run_window": ", fej=None",
    "vio.klt_tracks": ", equal_exposure=True",                               # 2026-12-24, cameras with separate exposure (V2_03)
    "robust.gnc": ", solver=None",                                           # 2026-12-29, what does the weighted solves
    "place.sc_distance": ", least=None",                                     # 2026-12-28, sensors that do not see all round
    "fusion.solve": ", max_iter=100, report=False",                          # 2026-12-28, how the solve went, on request
}

# Defaults changed on purpose since the freeze: the text now and the text frozen, with the date and the reason. An old call without the setting means
# something else now, so every chapter that relied on it was run again or names the old value.
CHANGED = {
    # 2026-12-28: without first estimates the filter gains 1028 to 1632 times the information of its start along global position and yaw, which nothing
    # measures. Every chapter names fej in its calls, so none of their numbers moved
    "vio.run_msckf": ("fej=True", "fej=False"),
}


@pytest.mark.parametrize("full", sorted(FROZEN["names"]))
def test_name_imports_with_same_kind_signature_and_value(full):
    mod, name = full.split(".")
    m = importlib.import_module("slamfoundry." + mod)
    assert hasattr(m, name), f"{full} (used by chapters {FROZEN['names'][full]['chapters']}) is gone"
    old, new = FROZEN["names"][full], freeze.describe(getattr(m, name))
    if new.get("signature"):                             # a class is printed with its module's real place; the frozen text has the flat name
        for flat, home in slamfoundry._HOME.items():
            new["signature"] = new["signature"].replace(f"'{home}.", f"'{flat}.")
    if full in ADDED:
        assert new["signature"].count(ADDED[full]) == 1, f"{full}: the recorded addition is not there"
        new["signature"] = new["signature"].replace(ADDED[full], "")
    if full in CHANGED:
        now, then = CHANGED[full]
        assert new["signature"].count(now) == 1 and old["signature"].count(then) == 1, f"{full}: the recorded change is not there"
        new["signature"] = new["signature"].replace(now, then)
    assert new["kind"] == old["kind"], f"{full}: {old['kind']} -> {new['kind']}"
    for key in ("signature", "digest", "shape", "dtype"):
        assert new.get(key) == old.get(key), f"{full}: {key} {old.get(key)} -> {new.get(key)}"


# Bit for bit can only hold where NumPy itself rounds as it did for the reference. Elsewhere tests/test_core_lie.py compares the
# same functions with 50-digit arithmetic. SURFACE_EXACT=1 forbids the skip (.github/workflows/test.yml sets it).
SAME_ARITHMETIC = pytest.mark.skipif(freeze.arithmetic() != FROZEN["arithmetic"] and not os.environ.get("SURFACE_EXACT"), reason="NumPy "
                                     "rounds differently here than where the reference was made: another processor, BLAS or version")


@SAME_ARITHMETIC
def test_lie_functions_return_what_they_returned():
    sk = {m: importlib.import_module("slamfoundry." + m) for m in ("lie", "graph", "vio", "calib", "spline", "imu", "pose")}
    new = freeze.golden(sk)
    assert set(new) == set(GOLD.files)
    bad = []
    for k in sorted(new):
        a, b = np.asarray(new[k]), GOLD[k]
        if a.shape != b.shape:
            bad.append(f"{k}: shape {b.shape} -> {a.shape}")
        elif not np.array_equal(a, b, equal_nan=True):
            bad.append(f"{k}: max |diff| {np.abs(a - b).max():.1e} (must be bit-identical)")
    assert not bad, "\n".join(bad)


@SAME_ARITHMETIC
def test_the_guard_catches_a_change():
    """The check on a case with a known outcome (CONTRIBUTING.md 'Before writing a check', rule 8): a one-ulp change to one
    golden output and a renamed parameter must both be reported."""
    sk = {m: importlib.import_module("slamfoundry." + m) for m in ("lie", "graph", "vio", "calib", "spline", "imu", "pose")}
    g = freeze.golden(sk)
    a = g["lie.exp_so3"].copy()
    a.flat[5] = np.nextafter(a.flat[5], 2.0)
    assert not np.array_equal(a, GOLD["lie.exp_so3"])
    def f(x, h=1e-6): pass
    def f2(x, step=1e-6): pass
    assert freeze.describe(f)["signature"] != freeze.describe(f2)["signature"]
