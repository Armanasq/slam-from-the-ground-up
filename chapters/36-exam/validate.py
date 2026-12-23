"""Chapter 36 lab: the exam's graders against independent answers, each tolerance against the reference's own spread
and against a typical wrong answer, and the pilot solutions graded.

Needs the answer key ($SLAM_EXTRA/exam_key, not in git): the pilot answers and task 1's practice draws live there.
Without it the script stops and says so.

Criteria, written before the first run (2026-12-19), after tolerances.json and before any pilot answer was graded:
  K1 the key on disk opens against key_digest.json: every task's salted SHA-256 matches
  G1 task 1 grader against evo: at the key's epoch, slamkit's Sim(3) scale and ATE (exam.task1_reference) equal
     evo's (associate_trajectories at 10 ms, align with correct_scale, APE translation RMSE): ATE within 1e-6 m,
     scale within 1e-6 relative, the same number of pairs (chapter 35's E1 standard)
  G2 task 2 reference: the finite-difference gradient of F (central, h = 1e-6, 300 random coordinates, no analytic
     Jacobian) at the grader's minimum is below 1e-4 in every coordinate, and at GTSAM's own answer above 1e-2
     somewhere: the grader's answer is a stationary point and GTSAM's is not
  G3 task 3 grader against evo: on each of the five ORB-SLAM3 runs, slamkit's SE(3) ATE equals evo's within 1e-6 m
     with the same number of pairs
  G4 task 4 grader against the injected labels: the key's own labels as an answer pass with 3 of 3; each of the five
     other orderings of the same labels fails
  A1 task 1, 20 practice draws (seeds 10000 to 10019, not the exam's): for epoch, scale, ATE, hidden time and hidden
     size, 3 x the 95th percentile of the pilot method's error <= tolerance <= wrong / 3, where wrong is the median
     error of a typical wrong answer: the naive epoch (the estimate's first pose at the first ground-truth sample)
     for epoch, scale and ATE; a guess at the middle of the flight for the hidden time; "no change" (size 1) for the
     hidden size
  A2 task 2: 3 x the disagreement of the two minimisers (G2's grader minimum against scipy least_squares with finite
     differences from GTSAM's answer) <= tolerance <= wrong / 3 for position, heading and cost, the wrong answer
     being the nearer of GTSAM's fixed point and the minimum of chapter 13's Lie-log residual (slamkit.graph)
  A3 task 3: the reference floor, max(chapter 02's P6 ATE, lever arm x sin(chapter 22's extrinsic error)) on V1_02,
     is at most a third of the bound; all five ORB-SLAM3 runs pass the grader; the pilot's trajectory with its
     positions scaled by 1.05 about their mean (a baseline 5 % off) fails it
  A4 task 4: the chance of passing by guessing among the six faults of the draw is at most 10 %
  P1 to P4 each pilot answer (exam_key/pilot) passes its grader; P5 the pilot's task 5 answer, graded by hand with
     the rubric (exam_key/pilot/task5_grade.json), scores 4 of 4
Registered 2026-12-20 after the owner's ruling of 2026-12-20 (A1 retired: rounding 3 x 0.7 s up to 3 s left the
window of 2.1 to 2.23 s; ledger.md), before any of its draws was made:
  A1r the hidden-time tolerance re-derived by the rule without rounding outside the window, on 20 fresh practice
     draws (seeds 10100 to 10119, the derivation set): t = 3 x the 95th percentile of the pilot method's error,
     rounded up to one significant digit, or to two or three if one leaves the window (t > wrong / 3); no admissible
     t if 3 x p95 > wrong / 3 already. That t is written to tolerances.json (hidden_time_s, with the date), and this
     script re-derives it and requires the committed value to equal it. Check, on 20 other fresh draws (seeds 10200
     to 10219, the held-out set): A1's condition, 3 x p95 <= tolerance <= wrong / 3, for all five task 1
     tolerances (the other four unchanged). Answerability, stated before the held-out draws: the window found by A1
     was 6 % wide, and a 95th percentile of 20 draws is set by the largest one or two errors, so the held-out
     window may close or move past t by chance; the bootstrap figure written in ledger.md from the derivation set
     says how often. The result stands either way
Registered 2026-12-21 after the owner's direction of that date ("redesign the hidden-time item if its formulation is
invalid; preserve the learning objective and difficulty"), before any of its draws was made:
  A1r2 the hidden time drawn over the detectable flight, judged by rates. Diagnosis (ledger.md; $SLAM_EXTRA/exam_key/a1r2_study.py
     --diagnose): make_exam drew t* in the middle 30 % of the flight, so a
     blind middle guess is off by a median of only 6.4 s (uniform: 0.15 x 85.3 s / 2), and the rule needs that to be
     9 x the pilot's 95th percentile (0.70 s), 6.3 s: the window's expected width is zero, and more draws do not open
     it (bootstrap of the 60 practice draws: open in 53 % of sets of 20, 70 % of sets of 320). Widening the span does
     not rescue the rule either: the pilot's error is a fixed function of where the change sits and how large it is,
     and near 21-22 % and 69-76 % of the flight, where the estimate's own scale wanders, it is 2 to 4 s, so the 95th
     percentile over any wide span is 1.8 to 2 s and 3 x / 3 x needs a span longer than the flight. The two factors
     of 3 stand for "a correct method passes" and "a guess fails"; here both rates are measured instead.
     Design: make_exam.SPAN = (0.15, 0.85): t* uniform over those poses (from 0.125 down and 0.92 up the pilot loses
     the split by 14 to 59 s on the diagnosis grid); the base run frozen (make_exam.BASE), since the cached run had
     moved with the estimator's code. Derivation, 300 fresh draws (seeds 10300 to 10599): t = the smallest multiple
     of the 0.1 s pose interval at which the pilot passes both hidden rows (time within t, size within the unchanged
     3 %) on at least 98 % of them; the committed hidden_time_s must equal it. Check, on 300 other fresh draws (seeds
     10600 to 10899): (a) the pilot passes both rows on at least 95 %; (b) the best blind guess, the middle of the
     flight, passes the time row for at most 10 % of make_exam's equally likely k* (A4's standard for guessing),
     counted over every k* in SPAN, and that count agrees with the hand value 2 t / W (W the span in seconds) to 2 k*;
     (c) "no change" fails the size row for every drawn ratio (|rho - 1| >= 1 - exp(-0.14) = 0.13); (d) epoch, scale
     and ATE keep A1's condition on these draws. Answerability, before the draws: resampling the diagnosis map (grid
     at 0.02, refined to 0.005 in the hard places) inside SPAN, 300 + 300 draws pass with probability 0.96 (100 + 100:
     0.82; 200 + 200: 0.93); t lands between 2.1 and 2.9 s in 90 % of resamples. The result stands either way
Registered 2026-12-21 under the owner's delegation, after A1r2's cause was found (ledger.md), before any of its draws
was made:
  A1r4 the hidden time scored as distance flown. The answer is still a time; its error is |s(t + E) - s(t* + E)| in
     metres, E the key's epoch and s the ground-truth path length (exam.distance_flown: the polyline through the 200 Hz
     ground-truth positions, its cumulative length linearly interpolated in time between samples, held at the ends).
     Span unchanged, make_exam.SPAN = 15-85 % of the flight. Derivation, 300 fresh draws (seeds 40000 to 40299):
     t_m = the smallest multiple of 0.1 m (0.1 to 10 m) at which the pilot passes the time row in metres and the
     unchanged 3 % size row on at least 98 %; the committed hidden_time_m must equal it. Judging, on 300 other fresh
     draws (seeds 41000 to 41299): the pilot passes both rows on at least 95 % AND the middle-of-flight guess passes
     the time row for at most 10 % of make_exam's equally likely k* (counted over every k* in SPAN). Reported, not
     judged: the best constant guess. Seeds disjoint from every earlier set (A1 10000-10019, A1r 10100-10119 and
     10200-10219, A1r2 10300-10899, diagnosis 20000-20001, A1r3 and A1r4 practice 30000-30013; a1r4_study.py --smoke
     checks it). Answerability, before the draws ($SLAM_EXTRA/exam_key/a1r4_study.py --grid, practice seed 30006, 846
     forced places x sizes): the pilot passes 97.3 % at 1.2 m, 97.9 % at 1.3 m, 98.0 % at 1.4 m, the middle guess 5 to
     6 % there. With M = 300 the floor is 285 of 300; P(clear) = 0.98 at a true rate of 97 %, 1.00 at 98 %, 0.85 at
     96 % (M = 200: 0.96 at 97 %; A1r2 had 0.87). If the derivation shows the pilot cannot reach 97 %, the line stops
     there. The result stands either way
--smoke: every check on the same data, with the trajectories of tasks 1 and 3 thinned to every 5th pose (task 1's
pilot answer is recomputed on the thinned estimate); the 20 practice draws and both task 2 solvers run in full.
Run: python chapters/36-exam/validate.py [--smoke]
"""
import itertools
import json
import re
import os
import sys
import tempfile
from pathlib import Path

EXTRA = Path(os.environ["SLAM_EXTRA"])
KEYDIR = EXTRA / "exam_key"
if not (KEYDIR / "key.json").exists():
    sys.exit(f"validate.py needs the answer key in {KEYDIR}; the graders alone run through exercise.py --task N")
os.environ["SLAM_EUROC"] = str(EXTRA / "euroc_heldout")
os.environ["SLAM_EXTRA"] = str(KEYDIR / "work")                     # slamkit.faults caches under $SLAM_EXTRA
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(KEYDIR)); sys.path.insert(0, str(KEYDIR / "solutions"))
import numpy as np                                                    # noqa: E402
from scipy.optimize import least_squares                             # noqa: E402
from scipy.sparse import csr_matrix                                   # noqa: E402
from scipy.stats import binom                                         # noqa: E402
from _common import C, REF, SMOKE, Results, plt                       # noqa: E402
from slamkit import datasets, exam, graph, opt, repro                 # noqa: E402
from slamkit import eval as slamkit_eval                               # noqa: E402

import make_exam                                                      # noqa: E402  (key folder: draw_task1, PILOT)
import task1 as sol1                                                  # noqa: E402

R = Results(__file__)
HERE = Path(__file__).resolve().parent
TOL = json.loads((HERE / "tolerances.json").read_text())
SEQ = "V1_02_medium"
tg, Tg, _ = datasets.euroc_groundtruth(SEQ)
THIN = 5 if SMOKE else 1

# ---- K1 ----
committed = json.loads((HERE / "key_digest.json").read_text())
try:
    KEY = exam.open_key(KEYDIR / "key.json", {k: v for k, v in committed.items() if k.startswith("task")})
    R.check("K1 key matches the committed digests", True, "task1, task4, task5")
except ValueError as err:
    R.check("K1 key matches the committed digests", False, str(err))
    R.write()


def evo_scores(t_ref, T_ref, t_est, T_est, scale):
    from evo.core import metrics, sync, trajectory
    ref = trajectory.PoseTrajectory3D(poses_se3=list(T_ref), timestamps=t_ref)
    est = trajectory.PoseTrajectory3D(poses_se3=list(T_est), timestamps=t_est)
    ref, est = sync.associate_trajectories(ref, est, max_diff=0.01)
    _, _, s = est.align(ref, correct_scale=scale)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, est))
    return ape.get_statistic(metrics.StatisticsType.rmse), s, est.num_poses


# ---- task 1: G1, A1, P1 ----
t1, T1 = exam.read_tum(HERE / "exam-data" / "task1_estimate.txt")
t1, T1 = t1[::THIN], T1[::THIN]
k1 = KEY["task1"]
ref1 = exam.task1_reference(t1, T1, tg, Tg, k1["epoch_s"])
ate_evo, s_evo, n_evo = evo_scores(tg, Tg, t1 + k1["epoch_s"], T1, True)
d_ate, d_s = abs(ate_evo - ref1["ate_m"]), abs(s_evo / ref1["scale"] - 1)
R.check("G1 task 1 grader equals evo", d_ate <= 1e-6 and d_s <= 1e-6 and n_evo == ref1["pairs"],
        f"ATE differs by {d_ate:.1e} m, scale by {d_s:.1e} relative, pairs {ref1['pairs']} and {n_evo}")   # the values are
#                                                          answers of task 1, and this line goes into results.json (public)

full = make_exam.PILOT()
err, wrong = [], []
for seed in range(10_000, 10_020):
    te, Te, kk = make_exam.draw_task1(np.random.default_rng(seed), full, make_exam.SPAN_2026_12_19)
    with tempfile.TemporaryDirectory() as d:
        exam.write_tum(f"{d}/e.txt", te, Te)
        a = sol1.solve(f"{d}/e.txt", tg, Tg)
    rr = exam.task1_reference(te, Te, tg, Tg, kk["epoch_s"])
    naive = tg[0] - te[0]
    rn = exam.task1_reference(te, Te, tg, Tg, naive)
    mid = 0.5 * (te[0] + te[-1])
    err.append([abs(a["epoch_s"] - kk["epoch_s"]), abs(a["scale"] / rr["scale"] - 1), abs(a["ate_m"] / rr["ate_m"] - 1),
                abs(a["hidden_time_s"] - kk["hidden_time_s"]), abs(a["hidden_size"] / kk["hidden_size"] - 1)])
    wrong.append([abs(naive - kk["epoch_s"]), abs(rn["scale"] / rr["scale"] - 1), abs(rn["ate_m"] / rr["ate_m"] - 1),
                  abs(mid - kk["hidden_time_s"]), abs(1 / kk["hidden_size"] - 1)])
p95, wmed = np.percentile(err, 95, axis=0), np.median(wrong, axis=0)
names1 = ["epoch_s", "scale_rel", "ate_rel", "hidden_time_s", "hidden_size_rel"]
tol1 = np.array([TOL["task1"][k if k in TOL["task1"] else k + "_2026_12_21"] for k in names1])   # hidden time: A1r2's 2.0 s
tol1_a1 = np.array([TOL["task1"].get(k + "_2026_12_19", t) for k, t in zip(names1, tol1)])   # A1 judges the tolerances as first written
ok1 = (3 * p95 <= tol1_a1) & (tol1_a1 <= wmed / 3)
R.check("A1 task 1 tolerances between spread and wrong answer", ok1.all(),
        "; ".join(f"{k}: 3 x {p:.3g} <= {t:g} <= {w:.3g} / 3 {'yes' if o else 'NO'}"
                  for k, p, t, w, o in zip(names1, p95, tol1_a1, wmed, ok1)))
R["a1_rows"] = [[k, f"{p:.2g}", f"{t:g}", f"{w:.2g}", bool(o)] for k, p, t, w, o in zip(names1, p95, tol1_a1, wmed, ok1)]


def task1_draws(seeds, span, raw=False):
    """Pilot-method errors and typical-wrong-answer errors of A1's five quantities on the practice draws of seeds, the
    hidden time drawn over `span` of the flight: their 95th percentiles and medians, or (raw) the per-draw rows. A
    sixth column (A1r4) is the hidden time's error as distance flown, |s(t) - s(t*)| in metres on the key's epoch."""
    er, wr = [], []
    for seed in seeds:
        te, Te, kk = make_exam.draw_task1(np.random.default_rng(seed), full, span)
        with tempfile.TemporaryDirectory() as d:
            exam.write_tum(f"{d}/e.txt", te, Te)
            a = sol1.solve(f"{d}/e.txt", tg, Tg)
        rr = exam.task1_reference(te, Te, tg, Tg, kk["epoch_s"])
        naive = tg[0] - te[0]
        rn = exam.task1_reference(te, Te, tg, Tg, naive)
        mid = 0.5 * (te[0] + te[-1])
        er.append([abs(a["epoch_s"] - kk["epoch_s"]), abs(a["scale"] / rr["scale"] - 1), abs(a["ate_m"] / rr["ate_m"] - 1),
                   abs(a["hidden_time_s"] - kk["hidden_time_s"]), abs(a["hidden_size"] / kk["hidden_size"] - 1),
                   float(abs(np.diff(exam.distance_flown(np.array([a["hidden_time_s"], kk["hidden_time_s"]]) + kk["epoch_s"], tg, Tg)))[0])])
        wr.append([abs(naive - kk["epoch_s"]), abs(rn["scale"] / rr["scale"] - 1), abs(rn["ate_m"] / rr["ate_m"] - 1),
                   abs(mid - kk["hidden_time_s"]), abs(1 / kk["hidden_size"] - 1),
                   float(abs(np.diff(exam.distance_flown(np.array([mid, kk["hidden_time_s"]]) + kk["epoch_s"], tg, Tg)))[0])])
    return (np.array(er), np.array(wr)) if raw else (np.percentile(er, 95, axis=0), np.median(wr, axis=0))


def round_up(x, digits):
    e = np.floor(np.log10(x)) - digits + 1
    return float(np.ceil(x / 10 ** e - 1e-9) * 10 ** e)


# A1r (registered after the owner's ruling of 2026-12-20)
p95_d, wmed_d = task1_draws(range(10_100, 10_120), make_exam.SPAN_2026_12_19)
lo_d, hi_d = 3 * p95_d[3], wmed_d[3] / 3
t_der = next((round_up(lo_d, k) for k in (1, 2, 3) if round_up(lo_d, k) <= hi_d), None)
p95_h, wmed_h = (x[:5] for x in task1_draws(range(10_200, 10_220), make_exam.SPAN_2026_12_19))   # A1r's five rows
tol1_a1r = np.array([TOL["task1"].get(k + "_2026_12_20", t) for k, t in zip(names1, tol1)])  # A1r judges its own 2.2 s
ok1r = (3 * p95_h <= tol1_a1r) & (tol1_a1r <= wmed_h / 3)
R.check("A1r (registered after the owner's ruling of 2026-12-20) task 1 tolerances between spread and wrong answer, held-out draws",
        t_der is not None and abs(TOL["task1"]["hidden_time_s_2026_12_20"] - t_der) < 1e-12 and ok1r.all(),
        f"derived hidden_time_s {t_der} (window {lo_d:.3g} to {hi_d:.3g} s), committed {TOL['task1']['hidden_time_s_2026_12_20']:g}; held out: "
        + "; ".join(f"{k}: 3 x {p:.3g} <= {t:g} <= {w:.3g} / 3 {'yes' if o else 'NO'}"
                    for k, p, t, w, o in zip(names1, p95_h, tol1_a1r, wmed_h, ok1r)))
R["a1r_rows"] = [[k, f"{p:.2g}", f"{t:g}", f"{w:.2g}", bool(o)] for k, p, t, w, o in zip(names1, p95_h, tol1_a1r, wmed_h, ok1r)]
R["a1r_der_lo"], R["a1r_der_hi"], R["a1r_tol"] = f"{lo_d:.3g}", f"{hi_d:.3g}", f"{t_der}"
R["a1r_ho_lo"], R["a1r_ho_hi"] = f"{3 * p95_h[3]:.3g}", f"{wmed_h[3] / 3:.3g}"
# A1r2 (registered 2026-12-21 after the owner's direction of that date)
SPAN = make_exam.SPAN
size_tol = TOL["task1"]["hidden_size_rel"]
pass_rate = lambda er, t: float(np.mean((er[:, 3] <= t) & (er[:, 4] <= size_tol)))   # the grader's two rows, as it compares
er_d, _ = task1_draws(range(10_300, 10_600), SPAN, raw=True)
cand = np.round(np.arange(1, 100) * 0.1, 1)                                    # multiples of the 0.1 s pose interval
t_der2 = float(next(c for c in cand if pass_rate(er_d, c) >= 0.98))
er_j, wr_j = task1_draws(range(10_600, 10_900), SPAN, raw=True)
tt = TOL["task1"]["hidden_time_s_2026_12_21"]                               # A1r2 judges its own 2.0 s
pilot_rate = pass_rate(er_j, tt)
tf = full["t"] - full["t"][0]                                                  # the estimate's clock, less its offset
ks = np.arange(int(SPAN[0] * len(tf)), int(SPAN[1] * len(tf)))                 # make_exam's k* values, equally likely
blind = float(np.mean(np.abs(tf[ks] - 0.5 * (tf[0] + tf[-1])) <= tt))
blind_hand = 2 * tt / ((SPAN[1] - SPAN[0]) * (tf[-1] - tf[0]))
size_blind = 1 - np.exp(-0.14)                                                 # "no change": the smallest |rho - 1|
p95_j, wmed_j = np.percentile(er_j, 95, axis=0), np.median(wr_j, axis=0)
ok3 = (3 * p95_j[:3] <= tol1[:3]) & (tol1[:3] <= wmed_j[:3] / 3)
ok_r2 = (abs(tt - t_der2) < 1e-9 and pilot_rate >= 0.95 and blind <= 0.10 and abs(blind - blind_hand) <= 2 / len(ks)
         and size_blind > TOL["task1"]["hidden_size_rel"] and ok3.all())
R.check("A1r2 (registered 2026-12-21 after the owner's direction) hidden time over the detectable flight: the pilot passes, a blind guess does not",
        ok_r2, f"derived {t_der2:g} s (the pilot passes {100 * pass_rate(er_d, t_der2):.1f} % of the derivation draws there), committed {tt:g} s; judging draws: "
        f"pilot passes time and size on {100 * pilot_rate:.0f} % (>= 95 %); blind middle guess passes {100 * blind:.1f} % "
        f"(by hand 2t/W {100 * blind_hand:.1f} %, <= 10 %); 'no change' size off by >= {size_blind:.2f}; "
        + "; ".join(f"{k}: 3 x {p:.3g} <= {t:g} <= {w:.3g} / 3 {'yes' if o else 'NO'}"
                    for k, p, t, w, o in zip(names1[:3], p95_j, tol1, wmed_j, ok3)))
R["a1r2_tol"], R["a1r2_der_pct"] = f"{t_der2:g}", f"{100 * pass_rate(er_d, t_der2):.1f}"
R["a1r2_pilot_pct"], R["a1r2_blind_pct"] = f"{100 * pilot_rate:.0f}", f"{100 * blind:.1f}"
R["a1r2_blind_old_pct"] = f"{100 * 2 * TOL['task1']['hidden_time_s_2026_12_20'] / ((make_exam.SPAN_2026_12_19[1] - make_exam.SPAN_2026_12_19[0]) * (tf[-1] - tf[0])):.0f}"
R["a1r2_time_p50"], R["a1r2_time_p95"] = f"{np.median(er_j[:, 3]):.1f}", f"{p95_j[3]:.1f}"
R["a1r2_time_max"], R["a1r2_size_p95"] = f"{er_j[:, 3].max():.1f}", f"{100 * p95_j[4]:.1f}"
R["a1r2_guess_med"] = f"{wmed_j[3]:.1f}"
# Why A1r2 failed (values only, no check): $SLAM_EXTRA/exam_key/a1r3_cause.py on practice seed 30005, change forced to
# every 0.5 % of 15-85 % of the flight x 6 sizes; the pilot, a one-model detector, and an oracle given all but t*
G6 = np.load(KEYDIR / "work" / "a1r3_t6_grid.npy"); G4 = np.load(KEYDIR / "work" / "a1r3_t4_grid.npy")
Or = np.load(KEYDIR / "work" / "a1r3_t8_oracle.npy")
hard = (G6[:, 0] >= 0.69 - 1e-9) & (G6[:, 0] < 0.75 - 1e-9)
R["a1r3_pilot_hard_pct"] = f"{100 * np.mean((G6[hard, 2] <= tt) & (G6[hard, 3] <= size_tol)):.0f}"
R["a1r3_onemodel_hard_pct"] = f"{100 * np.mean((G4[hard, 4] <= tt) & (G4[hard, 5] <= size_tol)):.0f}"
R["a1r3_oracle_hard_pct"], R["a1r3_oracle_hard_p95"] = f"{100 * np.mean(Or[hard] <= tt):.0f}", f"{np.percentile(Or[hard], 95):.1f}"
R["a1r3_oracle_span_pct"] = f"{100 * np.mean(Or <= tt):.0f}"
R["a1r3_pilot_span_pct"] = f"{100 * np.mean((G6[:, 2] <= tt) & (G6[:, 3] <= size_tol)):.0f}"
R["a1r3_p_floor_pct"] = f"{100 * binom.sf(int(np.ceil(0.95 * 300)) - 1, 300, np.mean((G6[:, 2] <= tt) & (G6[:, 3] <= size_tol))):.0f}"
_ig, _ie = slamkit_eval.associate(tg, full["t"], 0.01)
_v = np.linalg.norm(np.gradient(Tg[_ig, :3, 3], 0.1, axis=0), axis=1)
_f = (full["t"][_ie] - full["t"][0]) / (full["t"][-1] - full["t"][0])
R["a1r3_speed_hard"] = f"{np.median(_v[(_f >= 0.69) & (_f < 0.75)]):.1f}"
R["a1r3_speed_rest"] = f"{np.median(_v[((_f >= 0.15) & (_f < 0.69)) | ((_f >= 0.75) & (_f < 0.85))]):.1f}"
for k, p, w in zip(names1, p95_j, wmed_j):                                     # the tolerance table: judging draws
    R[f"t1_{k}_p95"], R[f"t1_{k}_wrong"] = f"{p:.2g}", f"{w:.2g}"
R["t1_mid_guess_pass_pct"] = f"{100 * np.mean(np.array(wrong)[:, 3] <= TOL['task1']['hidden_time_s_2026_12_19']):.0f}"
R["t1_mid_guess_pass_pct_new"] = f"{100 * np.mean(np.array(wrong)[:, 3] <= TOL['task1']['hidden_time_s_2026_12_20']):.0f}"
# A1r4 (registered 2026-12-21 under the owner's delegation): the hidden time scored as distance flown. Its derivation
# and judging draws were made once, by $SLAM_EXTRA/exam_key/a1r4_study.py through task1_draws above (seeds 40000-40299
# and 41000-41299); their per-draw errors are read back here, not drawn again.
_tl = np.arange(0, 10.0001, 0.005); _Tl = np.tile(np.eye(4), (len(_tl), 1, 1))
_Tl[:, :3, 3] = 1.3 * _tl[:, None] * np.array([0.6, 0.8, 0.0])               # known answer: s(t) = 1.3 t, held at the ends
_q = np.array([-1.0, 0.0012, 3.3337, 12.0])
line_err = float(np.abs(exam.distance_flown(_q, _tl, _Tl) - 1.3 * np.clip(_q, 0, 10)).max())
tm = TOL["task1"]["hidden_time_m"]
er_d4, er_j4 = (np.load(KEYDIR / "work" / f"a1r4_{w}.npy") for w in ("derive", "judge"))
rate4 = lambda er, t: float(np.mean((er[:, 5] <= t + 1e-9) & (er[:, 4] <= size_tol)))   # as grade_task1 compares
t_der4 = next((float(c) for c in np.round(np.arange(1, 101) * 0.1, 1) if rate4(er_d4, c) >= 0.98), None)
pilot4 = rate4(er_j4, tm)
d_mid4 = np.abs(exam.distance_flown(full["t"][ks], tg, Tg) - exam.distance_flown(0.5 * (full["t"][0] + full["t"][-1]), tg, Tg))
blind4 = float(np.mean(d_mid4 <= tm + 1e-9))                                  # over make_exam's k*, equally likely
ok_r4 = (line_err < 1e-9 and len(er_d4) == len(er_j4) == 300 and t_der4 is not None and abs(tm - t_der4) < 1e-9
         and pilot4 >= 0.95 and blind4 <= 0.10)
R.check("A1r4 (registered 2026-12-21 under the owner's delegation) hidden time scored as distance flown: the pilot passes, a blind guess does not",
        ok_r4, f"s(t) on a straight line off by {line_err:.0e} m; derived {t_der4} m (the pilot passes {100 * rate4(er_d4, t_der4 or tm):.1f} % "
        f"of the derivation draws there), committed {tm:g} m; judging draws: pilot passes time and size on {100 * pilot4:.1f} % "
        f"(>= 95 %); blind middle guess passes {100 * blind4:.1f} % of k* (<= 10 %)")
R["a1r4_tol"], R["a1r4_der_pct"] = f"{tm:g}", f"{100 * rate4(er_d4, tm):.1f}"
R["a1r4_pilot_pct"], R["a1r4_blind_pct"] = f"{100 * pilot4:.1f}", f"{100 * blind4:.1f}"
R["a1r4_m_p50"], R["a1r4_m_p95"] = f"{np.median(er_j4[:, 5]):.2f}", f"{np.percentile(er_j4[:, 5], 95):.2f}"
R["a1r4_m_max"], R["a1r4_guess_med_m"] = f"{er_j4[:, 5].max():.1f}", f"{np.median(d_mid4):.0f}"

if SMOKE:
    with tempfile.TemporaryDirectory() as d:
        exam.write_tum(f"{d}/e.txt", t1, T1)
        ans1 = sol1.solve(f"{d}/e.txt", tg, Tg)
else:
    ans1 = json.loads((KEYDIR / "pilot" / "task1.json").read_text())
rows1 = exam.grade_task1(ans1, k1, t1, T1, tg, Tg, TOL["task1"])
print(exam.table(rows1))
R.check("P1 pilot passes task 1", exam.passed(rows1, 1), "; ".join(f"{r['name']} {'ok' if r['ok'] else 'NO'}" for r in rows1))
R["p1_epoch_err_ms"] = f"{1e3 * abs(ans1['epoch_s'] - k1['epoch_s']):.1f}"
R["p1_time_err_s"] = f"{abs(ans1['hidden_time_s'] - k1['hidden_time_s']):.1f}"
R["p1_size_err_pct"] = f"{100 * abs(ans1['hidden_size'] / k1['hidden_size'] - 1):.2f}"

# ---- task 2: G2, A2, P2 ----
e2 = exam.read_edges(EXTRA / "exam" / "CSAIL.g2o")
n2 = int(e2["j"].max()) + 1
xs, Fs, xg = exam.task2_reference(e2)
idx = np.random.default_rng(1).choice(3 * (n2 - 1), 300, replace=False)


def fd_grad(x, h=1e-6):
    z = x[1:].ravel()
    out = []
    for k in idx:
        dz = np.zeros_like(z); dz[k] = h
        f = [exam.spec_cost(np.vstack([x[:1], (z + s * dz).reshape(-1, 3)]), e2) for s in (1, -1)]
        out.append((f[0] - f[1]) / (2 * h))
    return np.abs(out).max()


g_min, g_gt = fd_grad(xs), fd_grad(xg)
R.check("G2 task 2 reference is a stationary point, GTSAM's answer is not", g_min < 1e-4 and g_gt > 1e-2,
        f"largest finite-difference gradient {g_min:.1e} at the grader's minimum, {g_gt:.2f} at GTSAM's answer")
R["g2_grad_min"], R["g2_grad_gtsam"] = f"{g_min:.0e}", f"{g_gt:.1f}"
Lw = np.linalg.cholesky(e2["info"]).transpose(0, 2, 1)
rows_, cols_ = [], []
for m_, (i, j) in enumerate(zip(e2["i"], e2["j"])):
    for q in (i, j):
        if q:
            rows_ += [3 * m_ + a for a in range(3) for _ in range(3)]
            cols_ += [3 * (q - 1) + b for _ in range(3) for b in range(3)]
S = csr_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(3 * len(e2["i"]), 3 * (n2 - 1)))
full2 = lambda z: np.vstack([xg[:1], z.reshape(-1, 3)])
sp_ = least_squares(lambda z: np.einsum("mab,mb->ma", Lw, exam.spec_residual(full2(z), e2)).ravel(), xg[1:].ravel(),
                    jac="3-point", jac_sparsity=S, method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200,
                    tr_options=dict(atol=1e-14, btol=1e-14, maxiter=100000))
xsc = full2(sp_.x)
spread2 = [np.abs(xsc[:, :2] - xs[:, :2]).max(), np.abs(exam.wrap(xsc[:, 2] - xs[:, 2])).max(),
           abs(exam.spec_cost(xsc, e2) / Fs - 1)]
gr = graph.read_g2o(EXTRA / "exam" / "CSAIL.g2o")
X0 = graph.odometry_chain(graph.SE2, n2, gr["factors"])
Xl, _ = opt.solve(graph.PoseGraph(graph.SE2, n2, gr["factors"], fixed=[0]), X0.copy(), max_iter=100)
xl = np.stack([Xl[:, 0, 2], Xl[:, 1, 2], np.arctan2(Xl[:, 1, 0], Xl[:, 0, 0])], 1)
wrong2 = {}
for nm, xw in (("gtsam", xg), ("lie_log", xl)):
    xa = exam.gauge_align(xw, xs)
    wrong2[nm] = [np.abs(xa[:, :2] - xs[:, :2]).max(), np.abs(exam.wrap(xa[:, 2] - xs[:, 2])).max(),
                  abs(exam.spec_cost(xa, e2) / Fs - 1)]
w2 = np.minimum(wrong2["gtsam"], wrong2["lie_log"])
tol2 = np.array([TOL["task2"][k] for k in ("pos_m", "theta_rad", "cost_rel")])
ok2 = (3 * np.array(spread2) <= tol2) & (tol2 <= w2 / 3)
R.check("A2 task 2 tolerances between spread and wrong answer", ok2.all(),
        "; ".join(f"{k}: 3 x {s:.2g} <= {t:g} <= {w:.2g} / 3 {'yes' if o else 'NO'}"
                  for k, s, t, w, o in zip(("pos_m", "theta_rad", "cost_rel"), spread2, tol2, w2, ok2)))
R["a2_rows"] = [[k, f"{s:.2g}", f"{t:g}", f"{w:.2g}", bool(o)] for k, s, t, w, o in
                zip(("pos_m", "theta_rad", "cost_rel"), spread2, tol2, w2, ok2)]
for k, sv, wg, wl in zip(("pos", "theta", "cost"), spread2, wrong2["gtsam"], wrong2["lie_log"]):
    R[f"t2_{k}_spread"], R[f"t2_{k}_gtsam"], R[f"t2_{k}_log"] = f"{sv:.1e}", f"{wg:.1e}", f"{wl:.1e}"
R["t2_F"], R["t2_F_gtsam"] = f"{Fs:.4f}", f"{exam.spec_cost(xg, e2):.4f}"
R["t2_gtsam_mm"], R["t2_log_mm"] = f"{1e3 * wrong2['gtsam'][0]:.1f}", f"{1e3 * wrong2['lie_log'][0]:.1f}"
R["t2_gtsam_rel"], R["t2_log_rel"] = f"{wrong2['gtsam'][2]:.1e}", f"{wrong2['lie_log'][2]:.1e}"
R["t2_spread_m"], R["t2_n"], R["t2_m"] = f"{spread2[0]:.1e}", n2, len(e2["i"])
x2 = np.loadtxt(KEYDIR / "pilot" / "task2_poses.txt")[:, 1:]
rows2 = exam.grade_task2(x2, e2, xs, Fs, TOL["task2"])
print(exam.table(rows2))
R.check("P2 pilot passes task 2", exam.passed(rows2, 2), f"position {rows2[1]['yours']:.1e} m, heading {rows2[2]['yours']:.1e} rad")
R["p2_pos_m"] = f"{rows2[1]['yours']:.0e}"

# ---- task 3: G3, A3, P3 ----
t3 = TOL["task3"]
orb = []
for d in sorted((EXTRA / "orbslam3_runs" / "ch36_si" / SEQ).glob("run_*")):
    te, Te = repro.read_orbslam3_euroc(d / "f_traj.txt")
    te, Te = te[::THIN], Te[::THIN]
    s = repro.score(tg, Tg, te, Te, "se3", 0.01)
    ae, _, ne = evo_scores(tg, Tg, te, Te, False)
    orb.append((s["ate"], ae, s["pairs"], ne, exam.passed(exam.grade_task3(te, Te, "se3", tg, Tg, t3), 3)))
d3 = max(abs(a - b) for a, b, *_ in orb)
R.check("G3 task 3 grader equals evo on ORB-SLAM3", d3 <= 1e-6 and all(p == q for _, _, p, q, _ in orb),
        f"largest difference {d3:.1e} m over {len(orb)} runs")
R["orb_runs_mm"] = ", ".join(f"{a * 1e3:.1f}" for a, *_ in orb)
R["orb_median_mm"] = f"{np.median([a for a, *_ in orb]) * 1e3:.1f}"
lever = np.linalg.norm(datasets.euroc_vicon(SEQ)[2][:3, 3])
CH = {c: json.loads((HERE.parent / c / "results.json").read_text())["values"] for c in ("02-scoring", "22-continuous-time")}
floor = max(float(CH["02-scoring"]["p6_ate_mm"]) / 1e3, lever * np.sin(np.radians(float(CH["22-continuous-time"]["extr_deg"]))))
tp, Tp = exam.read_tum(KEYDIR / "pilot" / "task3_traj.txt")
tp, Tp = tp[::THIN], Tp[::THIN]
Tw = Tp.copy(); Tw[:, :3, 3] = Tp[:, :3, 3].mean(0) + 1.05 * (Tp[:, :3, 3] - Tp[:, :3, 3].mean(0))
roww = exam.grade_task3(tp, Tw, "se3", tg, Tg, t3)
R.check("A3 task 3 bound resolvable, reference passes, a wrong answer fails",
        floor <= t3["bound_m"] / 3 and all(o[-1] for o in orb) and not exam.passed(roww, 3),
        f"floor {floor * 1e3:.1f} mm against bound {t3['bound_m'] * 1e3:.0f} mm; ORB-SLAM3 runs pass: "
        f"{sum(o[-1] for o in orb)} of {len(orb)}; scale 1.05: ATE {roww[0]['yours'] * 1e3:.1f} mm")
R["t3_floor_mm"], R["t3_bound_mm"] = f"{floor * 1e3:.1f}", f"{t3['bound_m'] * 1e3:.0f}"
R["t3_wrong_mm"] = f"{roww[0]['yours'] * 1e3:.1f}"
mode3 = json.loads((KEYDIR / "pilot" / "task3.json").read_text())["mode"]
rows3 = exam.grade_task3(tp, Tp, mode3, tg, Tg, t3)
print(exam.table(rows3))
R.check("P3 pilot passes task 3", exam.passed(rows3, 3), f"ATE {rows3[0]['yours'] * 1e3:.1f} mm, covers {rows3[1]['yours']:.0%}")
R["p3_ate_mm"], R["p3_cover_pct"] = f"{rows3[0]['yours'] * 1e3:.1f}", f"{100 * rows3[1]['yours']:.0f}"
R["p3_ratio"] = f"{rows3[0]['yours'] / t3['bound_m']:.2f}"

spread3 = re.findall(r"ATE ([\d.]+) mm", (KEYDIR / "t3_spread.log").read_text())          # t3_spread.py: ten starts, current code
R["p3_spread_lo"], R["p3_spread_hi"], R["p3_spread_n"] = min(spread3, key=float), max(spread3, key=float), len(spread3)

# ---- task 4: G4, A4, T4, P4 ----
lab = KEY["task4"]["labels"]
t4 = TOL["task4"]
own = exam.passed(exam.grade_task4(dict(lab), lab, t4), 4)
perms = [dict(zip(lab, p)) for p in itertools.permutations(lab.values()) if list(p) != list(lab.values())]
R.check("G4 task 4 grader against the injected labels", own and not any(exam.passed(exam.grade_task4(p, lab, t4), 4) for p in perms),
        f"the key's labels pass; {len(perms)} reorderings fail")
import t4_study as t4s                                                # noqa: E402  (key folder: T4's design and counting)
pool4 = json.loads((KEYDIR / "work" / "t4_pool.json").read_text())
p_guess = t4s.guess(len(pool4), len(lab), t4["need"])                 # the better of independent and distinct labels
R.check("A4 guessing passes task 4 at most 10 % of the time", p_guess <= 0.10, f"{100 * p_guess:.1f} %")
R["t4_guess_pct"] = f"{100 * p_guess:.1f}"
named = json.loads((KEYDIR / "work" / "t4_judge" / "answers.json").read_text())       # run_<fault>_<nn>: the label the pilot gave
acc4 = {f: np.mean([v == f for k, v in named.items() if k[4:-3] == f]) for f in t4s.MSTAR}
pass4 = t4s.pass_rate({f: acc4[f] for f in pool4}, len(lab), t4["need"])
R.check("T4 (registered 2026-12-23) task 4 can be answered on this flight: the pilot's script passes, a blind guess does not",
        len(pool4) >= 4 and pass4 >= 0.80 and p_guess <= 0.10, "named on 24 fresh draws each: " + ", ".join(f"{f} {v:.2f}" for f, v in acc4.items())
        + f"; pool of {len(pool4)}; the pilot passes {100 * pass4:.1f} % of exams (>= 80 %), the best blind guess {100 * p_guess:.1f} % (<= 10 %)")
R["t4_draws"] = t4s.STAGE["judge"][1]
R["t4_pilot_pct"] = f"{100 * pass4:.1f}"
for f, v in acc4.items():
    R[f"t4_acc_{f}"] = f"{100 * v:.0f}"
ans4 = json.loads((KEYDIR / "pilot" / "task4.json").read_text())
rows4 = exam.grade_task4(ans4, lab, t4)
print(exam.table(rows4))
R.check("P4 pilot passes task 4", exam.passed(rows4, 4), f"{rows4[-1]['yours']} of {len(lab)}")
R["p4_n"] = rows4[-1]["yours"]

# ---- task 5: P5 ----
g5 = json.loads((KEYDIR / "pilot" / "task5_grade.json").read_text())
n5 = sum(g5[k] for k in ("assumptions", "data", "claimed_number", "failure_condition"))
R.check("P5 pilot's task 5 answer scores 4 of 4 by the rubric", n5 >= TOL["task5"]["need"], f"{n5} of 4")
R["p5_n"] = n5

# ---- figure: each tolerance between the spread and the wrong answer ----
rows = [(f"1 {k}", p, t, w) for k, p, t, w in zip(("epoch", "scale", "ATE", "hidden time", "hidden size"), p95_j, tol1, wmed_j)]   # A1r2's judging draws
rows[3] = ("1 hidden time (m flown)", np.percentile(er_j4[:, 5], 95), tm, np.median(d_mid4))                     # A1r4's
rows += [(f"2 {k}", s, t, w) for k, s, t, w in zip(("position", "heading", "cost"), spread2, tol2, w2)]
rows += [("3 ATE bound", floor, t3["bound_m"], roww[0]["yours"])]
f, ax = plt.subplots(figsize=(6.4, 3.6))
for k, (nm, s, t, w) in enumerate(rows):
    y = len(rows) - k
    ax.plot([s / t, w / t], [y, y], color="#cccccc", lw=1, zorder=1)
    ax.scatter(s / t, y, marker="o", color=C[0], zorder=2, label="reference spread" if k == 0 else None)
    ax.scatter(w / t, y, marker="x", color=C[1], zorder=2, label="typical wrong answer" if k == 0 else None)
ax.axvline(1, color=REF, lw=1); ax.axvline(1 / 3, color=REF, lw=0.8, ls=":"); ax.axvline(3, color=REF, lw=0.8, ls=":")
ax.text(1, len(rows) + 0.6, "tolerance", ha="center", fontsize=8)
ax.set_xscale("log"); ax.set_yticks(range(len(rows), 0, -1)); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("multiple of the tolerance"); ax.set_ylim(0.3, len(rows) + 1); ax.legend(loc="upper left", fontsize=8)
R.fig(f, "exam-tolerances")
R.write()
