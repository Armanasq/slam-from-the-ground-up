# Chapter 36 ledger

One entry per failed check, and the design failures met on the way. Checks were written in `validate.py` on
2026-12-19 after `tolerances.json` and before any pilot answer was graded, and have not been changed since.
Scratch tests named here are in `scratch/ch36-probe/`.

## Smoke run 1 and full run, 2026-12-19

Passed: K1, G1 (slamkit and evo equal to 1e-6 with 836 pairs), G2, A2, A3, A4, G3, G4, P1 to P5. Failed: A1. No
warnings (both runs under `python -W error`).

### A1 the hidden-time tolerance of task 1 is not a third of a blind guess's error

Symptom: for task 1's hidden time, 3 x the pilot method's 95th-percentile error is 2.1 s and the median error of a
guess at the middle of the flight is 6.7 s, so the rule asks for a tolerance between 2.1 and 2.23 s. The tolerance
written is 3 s. The other four task 1 tolerances, and all of tasks 2 and 3, satisfy the rule.
Test: the arithmetic of the rule on the 20 practice draws (results.smoke.json, t1_hidden_time_s_p95 and _wrong):
the admissible window is 0.13 s wide, and "rounded up to one significant digit" moved 2.1 s to 3 s, outside it. A
middle-of-flight guess lands within 3 s on 20 % of the practice draws.
Cause: the rounding step of the rule, on a quantity whose window between spread and wrong answer is narrow. The
estimator's own scale wander limits the pilot's method to about 0.7 s. The hidden-size row (3 %) and the kind row
still separate a blind guess, so a reader cannot pass the hidden part by guessing the time alone. Open: the
tolerance stays at 3 s because it was written before the run.

## Design failures met before the checks (no check failed; recorded because they changed what was built)

### GTSAM is not the reference for task 2 (probe p4.py, p5.py)

Symptom: GTSAM 4's Levenberg-Marquardt on CSAIL stops at F = 40.5612; a Gauss-Newton with the exact Jacobian of
the same residual reaches 40.5551, 5.5 mm away. Test: the central-difference gradient of F (no analytic Jacobian)
is 2e-7 at the Gauss-Newton answer and 0.24 at GTSAM's; scipy least_squares with finite differences, started at
GTSAM's answer, reaches the Gauss-Newton answer to 6.5e-6 m. Cause: GTSAM's BetweenFactor leaves the Jacobian of
the Pose2 chart out (chapter 13, B3), so its fixed point is not the minimum. The grader polishes GTSAM's answer with
the exact Jacobian; GTSAM's own answer became a known wrong answer for A2.

### The public generator revealed task 1's hidden defect

Symptom: the first make_exam.py lived in chapters/36-exam and its docstring and code named the defect, and the
grader's field names did too. Test: reading the files a reader can see. Fix: the generator moved to
$SLAM_EXTRA/exam_key, the answer fields became hidden_kind, hidden_time_s and hidden_size with a list of six kinds,
and the first draw was discarded before anyone saw it (its run was killed before the key was written).

### Unclosed files (ResourceWarning) in the graders

Symptom: ResourceWarning on open() in exam.read_edges and open_key. Fix: with-blocks. Closed.

## Owner's ruling of 2026-12-20: A1 retired, replaced by A1r

The owner retired A1 (the check could not pass as written: rounding 3 x 0.7 s up to one significant digit left the
window). `decisions.json` records it. A1 keeps judging the tolerance it was written for (3 s, kept in
`tolerances.json` as `hidden_time_s_2026_12_19`), so its result is unchanged.

Derivation, before any held-out draw (`validate.py`, A1r; first run as a separate script on the derivation set
only): 20 fresh practice draws, seeds 10100 to 10119. The pilot's hidden-time errors run from 0.0 to 1.1 s (95th
percentile 0.72 s), the middle-of-flight guess's median error is 7.75 s, so the window is 2.16 to 2.58 s. One
significant digit (3 s) leaves it; two give 2.2 s. `tolerances.json` now says 2.2 s (changed 2026-12-20; the key
digests cover the key's parts, not the tolerances, so `key_digest.json` is unchanged).
Answerability, written before the held-out draws (seeds 10200 to 10219): resampling the derivation set's errors and
wrong answers, a fresh set of 20 keeps 2.2 s inside its window 62 % of the time. A1r is close to a coin flip with
20 draws, because the 95th percentile of 20 is set by the largest one or two errors (the pilot's errors come in
steps of 0.1 s). The result stands either way.

### A1r fails on the held-out draws (smoke and full run, 2026-12-20)

Symptom: on seeds 10200 to 10219 the pilot's 95th-percentile error is 0.705 s (3 x = 2.1 s), as on the derivation
set, but the median error of the middle-of-flight guess is 3.85 s, half the derivation set's 7.75 s, so the rule's
window runs from 2.1 s down to 1.28 s: it is empty, and no tolerance could pass. The other four task 1 tolerances
pass on the held-out draws.
Test (`scratch/ch36-a1r/heldout_cause.py`, the derivation script on the held-out seeds): the guess's errors are
0.2 to 11.9 s, with 12 of 20 under 4 s; on the derivation set 6 of 20 were under 4 s. The pilot's errors are 0.1 to
0.8 s on both sets.
Cause: the typical wrong answer for the hidden time is itself a wide distribution (the defect is drawn anywhere in
the flight, and the middle guess is right whenever it lands near the middle), and its median over 20 draws moves by
a factor of two between sets. The rule's window for this quantity is narrower than that sampling spread, so the rule
cannot place a hidden-time tolerance with 20 draws; the bootstrap figure above (62 %) already said it was near a coin
flip. The task stays protected by the kind and size rows, which pass on both sets. Open: A1r stays failed; the 2.2 s
tolerance stays committed, because it was written before the held-out draws.

## Owner's direction of 2026-12-21: the hidden-time item redesigned (A1r2)

Direction: "Redesign the hidden-time examination item if its current formulation is technically or pedagogically
invalid. Preserve the intended learning objective and difficulty." Scripts: `$SLAM_EXTRA/exam_key/a1r2_study.py`
(`--smoke`, `--diagnose`, `--derive`; kept with the key because it imports the pilot's method; it prints no key value).
A reboot at 11:26 killed the first runs; the key was checked against `key_digest.json` (unchanged, it opened) and
every run below was redone from its smoke.

### A cause found first: the practice draws no longer came from the exam's base run

Symptom: rerunning A1r's held-out draws gave the pilot a 95th percentile of 1.21 s where `results.json` (2026-12-20)
records 0.705 s; the guess medians matched to the digit. Test: `slamkit.faults.run` keys its cache on the estimator's
source, so after the IMU fix of 2026-12-20 (02608d8) `make_exam.PILOT()` recomputed a run up to 7.5 cm from the one
the exam was drawn from; the cached 2026-12-19 run rebuilds the committed estimate from the key to 5e-7 m (TUM
rounding). Fix: that run is frozen as `exam_key/base_run_2026_12_19.pkl` and `PILOT()` loads it. Smoke: A1's 20 draws
then reproduce the 2026-12-19 record exactly (95th percentiles 0.0011 s, 1.7e-8, 2.2e-7, 0.7 s, 0.0069). Any
`validate.py` run between 2026-12-20 08:44 and this fix would have judged task 1 on another trajectory.

### Diagnosis

- Draw distribution: `make_exam` drew the change at a pose uniform in the middle 30 % of the flight (all 60 practice
  draws at 35 to 64 %). A blind middle guess is then off by 0 to 12.8 s, median 6.4 s; the rule needs that median to
  be 9 times the pilot's 95th percentile (0.70 s), 6.3 s. The window's expected width is 0.03 s.
- Too few draws: not the cause. Bootstrapping the 60 practice draws, the window is open in 53 % of sets of 20 and
  70 % of sets of 320; its ends close in on each other (3 x p95 90 % interval 1.80 to 2.44 s at 20 draws, 2.10 to 2.12
  s at 320; wrong / 3 1.28 to 2.75 s, then 1.87 to 2.33 s).
- The pilot's error is a fixed function of where the change sits and how large it is (a draw's seed otherwise moves only
  the frame, the clock and the first scale; grid of 90 places x 6 sizes). Median 0.4 s; 2 to 4 s at 21 to 22 % and 69 to 76 % of the flight,
  where the estimate's own scale wanders and the split snaps to it; 14 to 59 s below 12.5 % and above 92 %, where the
  short segment cannot fix a second scale. Smaller changes are harder (95th percentile 2.1 s at |log rho| 0.14, 1.4 s
  at 0.26).
- The rule: widening the span lengthens the blind guess's error, but brings in the 2 to 4 s places, so the pilot's
  95th percentile becomes 1.8 to 2 s, and 3 x / 3 x then needs a span longer than the flight. The rule cannot be met
  for this quantity on this flight with any draw distribution.
- Scoring metric: time normalised by flight length divides both sides of the rule by the same 85.3 s and changes
  nothing. Rank among candidate events needs a candidate set the task does not have. An interval with stated coverage
  re-expresses the same ratio (span of possible times over localisation error) and changes what readers hand in.

Verdict: invalid, by the draw distribution (the window's expected width is zero) and by the rule as applied to a
time with a bounded uniform prior (no span satisfies it); not by the number of draws or the metric's units.

### Redesign and A1r2

The change is drawn over 15 to 85 % of the flight (`make_exam.SPAN`, inside the 13 to 91 % where the pilot keeps the
split), and the rule's two factors of 3 are replaced for this row by the rates they stood for: a correct method
passes, a guess fails. Derived on 300 fresh draws (seeds 10300 to 10599): the pilot passes time and size on 98.3 % at
2.0 s and 97.3 % at 1.9 s, so the tolerance is 2.0 s. A blind guess passes the time row on 2 x 2.0 / 59.8 s = 6.7 % of
draws, against 2 x 2.2 / 25.6 s = 17 % before. Task 1 was redrawn once with `make_exam.py --redraw-task1` (the
2026-12-19 draw stays in the key and in `key_digest.json` as `task1_2026_12_19`; tasks 4 and 5 and their digests are
unchanged), and the pilot's unchanged method passes it. Answerability before the judging draws (seeds 10600 to
10899), from the diagnosis map: the pilot passes 95.9 % of draws at 2.0 s over the span, so A1r2's 95 % floor is met
only about three times in four; the derivation set's 98.3 % was on the lucky side.

### A1r2's result (judged 2026-12-21, in `validate.py --smoke`; the draws are the same in the full run)

FAIL. Derived 2.0 s (pilot 98.3 % on seeds 10300-10599); on the judging seeds 10600-10899 the pilot passes time and
size on 94.0 % (282 of 300) against the 95 % floor; the blind middle guess passes 6.7 % (hand value 2 x 2.0 / 59.8 s =
6.7 %); "no change" fails the size row; epoch, scale and ATE keep A1's condition. Before the judging the two
answerability figures written above disagreed (`validate.py`: 0.96 for derivation and judging together, with t free;
this ledger: about three in four with t fixed at 2.0 s); the second is the one that applied once t was 2.0 s.
Cause test (`$SLAM_EXTRA/exam_key/a1r2_cause.py`, log beside it): all 18 misses lie at 69 to 75 % of the flight, the place
the diagnosis map names; forcing each miss's place and size with two other frame seeds (20000, 20001) gives the same
errors to the digit, and 20 passing draws forced the same way all pass. The failure is a property of the estimate at
those places, not of the pipeline. One miss is at exactly 2.0 s and fails by rounding (the grader compares the same
way); counting it, 283 of 300 (94.3 %) still misses the floor. Difficulty, measured on the judging draws: the pilot's
time error p50 0.4 s, p95 2.1 s, max 4.0 s (middle 30 %: p95 0.70 s, every draw within 2.2 s); a blind guess passes
6.7 % (was 17 %). The item is harder than before for a correct method and for a guess. Open: whether the redesigned
item stands is the owner's call; the tolerance and the redraw stay as registered.

## 2026-12-21: why A1r2's misses sit at 69-75 % of the flight (owner's direction: find the cause, fix it if it is the pilot's)

Practice draws only (seed 30000+, change forced by place and size); no judging draw and no key value was used or
printed. Script `$SLAM_EXTRA/exam_key/a1r3_cause.py`, logs `a1r3_cause_test.log`, `a1r3_t4.log` to `a1r3_t8.log`
beside it, grids in `exam_key/work/a1r3_*.npy`. Load average 27 to 120 during the runs, 6 workers, one BLAS thread.

Mechanisms, written before any test: M1 the base estimate's own error makes a high local baseline there; M2 the
defect's own signal is weak there (little motion after the change); M3 the detector is mis-specified (two independent
Sim(3), ranked by the whole flight's squared error, rather than a local or a one-model test); M4 a tracking gap or
reset; M5 a time-base or scoring error.

Smoke (criteria written before running): the change injected into ground truth itself is found by the pilot to the
pose (0.1 s; the pose at k* lies on both scales) with size error below 1e-6 at 30, 50, 70, 72 and 75 %: PASS (size
error at most 6e-9). An independent closed-form profile (Umeyama's SSE from cumulative sums) gives the pilot's split
to the pose: PASS. The run has 855 poses at 0.1 s over 85.4 s: PASS. The first try stopped on a false assumption:
only poses 10-845 pair with ground truth, because the ground truth starts 1 s after the run and ends 0.9 s before it.
The script now asserts that. The tests' detectors each passed the same ground-truth smoke before use.

Tests, one factor each:
- M4, M5: no keyframe gap (0.100 s steps throughout), no ground-truth gap over 20 ms, and 150 KLT tracks (the cap)
  everywhere in 15-85 %. At 70 % the pilot's epoch is off by 1.1 ms. All rejected.
- M3, criterion: a local test (the two fits held fixed, each pose charged to the fit that explains it, iterated)
  returns the pilot's split on all 846 grid points (141 places x 6 sizes). Rejected.
- M3, model: one Sim(3) with a continuous rescaling from the split (the generating model). It passes 76.4 % in
  69-75 %, the same as the pilot's 76.4 %, and does worse elsewhere (span 87.5 % against 96.1 %). Rejected.
- M1, as a scale: the base estimate's own scale in 3 s windows changes by at most 2.5 % (|log ratio| <= 0.025)
  over 60-80 %, against drawn changes of 0.14 to 0.26. No competing change exists in the base. Rejected as stated.
- M2: ground-truth speed is 0.42 m/s (median) at 69-75 %, against 0.9 to 1.4 m/s elsewhere. There are two near-hovers,
  at 66.5-68.5 % and 71.5-74.5 %, where the drone moves 0.13 m in the 2 s after 72 %. With the change applied to
  ground truth (no estimator error), moving the split 2 s later from 72 % raises the split SSE by only 0.06 % of the
  no-split SSE; at 30 % the rise is 5 to 15 %. The trough is flat across the pause (figure `a1r3_cause.png`, dotted).
- Decisive, an oracle given everything but the time (the base's alignment to ground truth and the true size): it
  finds the time within 2.0 s on 80.6 % of grid points in 69-75 % (p95 2.7 s, max 3.6 s), against the pilot's 76.4 %.
  Over 15-85 % the oracle reaches 97.1 % and the pilot 96.1 %.

Cause: M2 together with the estimator's own centimetre-level error (6.0 cm median residual there). A scale change
moves poses only by |rho - 1| times their distance from where it happened. In a near-hover that distance stays at
centimetres for seconds, so every split in the pause predicts nearly the same estimate, and the estimator's own error
picks among them. The local signal-to-baseline ratio over the 2 s on either side is not below 1 (min 2.5, median 6;
`a1r3_t5.log`). Even so, with the nuisance parameters fitted, or given exactly as for the oracle, it is not enough
to hold the time to 2 s. The pilot is within 4 points of the oracle in the stretch and over the span. This is a limit
of the task on this flight, not a defect of the pilot. Nothing was fixed, and A1r3 was not registered or run.
A1r2's FAIL stands, and the tolerance, the span and the redraw stay as registered.

Answerability, which settles it: with the pilot at 96.1 % (grid) or 96.2 % (A1r2's 600 draws pooled), 300 judging
draws reach the 95 % floor with probability 0.87 to 0.89. A1r2's 94.0 % sits in the remaining 11 to 13 %. That
matches the ledger's own pre-judging figure of "about three times in four", read with the larger diagnosis map.

Residual risk: the oracle is least squares, the optimum for white noise. A detector that knew the covariance of this
run's own error could do somewhat better. No reader has that covariance, and the run is a single realisation, so it
cannot be estimated from the exam data.

Changed: `validate.py` reports these numbers as values (a1r3_*; no check added or changed). `index.qmd` gains the
section "Why nobody can find the change between 69 and 75 %" and its figure. The pilot (`solutions/task1.py`) is
unchanged. The detectors tested live only in `a1r3_cause.py`. Proposed wording for the task statement is in the
report to the owner and has not been applied.

Verification: the full `validate.py` (2026-12-21 15:30-15:36, load 97 at start and 17 at end) gives the same verdicts as
before: A1, A1r and A1r2 FAIL, everything else PASS. results.json carries the a1r3_* values the text cites. These
values matched the logs in an isolated smoke run before that (pilot 76, one-model 76, oracle 81 % in 69-75 %;
p_floor 87 %).

## A1r4: the hidden time scored as distance flown (registered 2026-12-21 under the owner's delegation, after A1r2's cause was found)

The owner chose to score in the distance-travelled domain. The task and the answer (a time) are unchanged; the error
is |s(t_est) - s(t*)|, the ground-truth path length between the two times, against a tolerance in metres. A scale
change shows only in proportion to the distance flown after it, so this scores what the trajectory can show.

Registration, written before any draw (also in `validate.py`'s docstring):
- Metric: s(t) = `exam.distance_flown`, the length of the polyline through the 200 Hz ground-truth positions, its
  cumulative length linearly interpolated in time between samples and held at the ends; both times go onto the ground
  truth's clock with the key's epoch. Decimating the ground truth to 50 Hz changes the flight's 75.89 m by 1 cm, so
  Vicon noise does not inflate it.
- Derivation: as A1r2's but in metres. On 300 fresh draws (seeds 40000-40299), the tolerance is the smallest multiple
  of 0.1 m (grid 0.1 to 10 m) at which the pilot passes the time row (in metres) and the unchanged 3 % size row on at
  least 98 %.
- Judging: on 300 other fresh draws (seeds 41000-41299), the pilot passes both rows on at least 95 % AND the
  middle-of-flight guess passes the time row for at most 10 % of make_exam's equally likely k*. The best constant
  guess is reported, not judged.
- Span: 15-85 % of the flight, as now.
- Seeds: earlier sets were A1 10000-10019, A1r 10100-10119 and 10200-10219, A1r2 10300-10899, diagnosis 20000 and
  20001, A1r3 practice 30000-30005, and A1r4's own practice 30006-30013. None meets 40000-40299 or 41000-41299, and
  those two do not meet each other (`a1r4_study.py --smoke`, S5).

Answerability, computed first (`$SLAM_EXTRA/exam_key/a1r4_study.py --grid`, log `a1r4_grid.log`; practice seed
30006, the pilot's signed time error on 141 places x 6 sizes, converted to metres): the pilot passes 95.3 % at 1.0 m,
97.3 % at 1.2 m, 97.9 % at 1.3 m and 98.0 % at 1.4 m. The size row never fails. The middle guess passes 5.0 to 5.9 %
there and the best constant guess 7.5 to 8.0 %. M = 300 judging draws (floor 285): P(clear 95 %) = 0.98 if the true
rate is 97 %, 1.00 at 98 %, 0.85 at 96 %. M = 200 would give 0.96 at 97 %. A1r2 had 0.87. If the derivation shows
the pilot cannot reach 97 %, the line stops there.

Smoke (`a1r4_study.py --smoke`, log `a1r4_smoke.log`; criteria in the script before it ran): S1 s(t) on a hand-built
straight line at 1.3 m/s equals 1.3 t, held at the ends, to 2.4e-13 m (PASS); S2 s at the end of V1_02 equals evo's
`path_length` of the whole ground truth to 1.7e-13 m (PASS); S3 four practice draws (30010-30013) end to end: every
metre error is at most the ground truth's top speed (2.19 m/s) times the time error (PASS); S5 seeds disjoint (PASS).
No warnings.

Derivation (run once, `a1r4_derive.log`): 1.2 m; the pilot passes 98.3 % of seeds 40000-40299 there (97 % is first
reached at 1.0 m; the size row passes on all 300). Its error as distance flown: p50 0.40 m, p95 0.87 m, max 2.28 m.
The pilot can reach 97 %, so the line goes on to the judging draws at 1.2 m.

Judging (run once, `a1r4_judge.log`), seeds 41000-41299 at 1.2 m: **PASS**. The pilot passes time and size on
98.0 % (294 of 300; floor 95 %); the middle-of-flight guess passes 5.0 % of k* (limit 10 %); the best constant
guess, reported only, passes 7.5 %. The size row failed on none. The pilot's error is p50 0.41 m, p95 0.91 m and
max 2.62 m as distance flown (p95 2.0 s as time). A1, A1r and A1r2 keep their recorded FAILs.

### A1r4 resumed 2026-12-22 (the previous session died in a reboot after the judging draw)

Review of the registration, before touching anything: the derivation and the judging draw had already been run once
each (`a1r4_derive.log` 17:09:52, `a1r4_judge.log` 17:10:29 on 2026-12-21, after the smoke at 17:06:47 and the grid at
17:08:47; `validate.py`'s registration text was saved at 17:09:14, before the derivation finished). They were not run
again; their saved per-draw errors (`work/a1r4_derive.npy`, `work/a1r4_judge.npy`) recount to the logged 98.3 % at
1.2 m and 98.0 %. Seeds: 40000-40299 and 41000-41299 meet no earlier set (grep of every key-folder script: A1 10000-,
A1r 10100-/10200-, A1r2 10300-10899, diagnosis 20000-20001, practice 30000-30013; the exam's own draw uses a secret
seed). Metric: `exam.distance_flown` is the cumulative polyline length interpolated in time and held at the ends, as
written; an independent known answer (scratch script, a straight line at 0.7 m/s: s = 0.7 t to 4e-15 m; out and back
over 10 m: s = 20 m, not the displacement 0) passes. The smoke (`a1r4_study.py --smoke`) re-run after the reboot
gives the same five PASS lines. No defect in the registration was found, so nothing in it was changed.

Defect found in the working tree, not in the registration: the A1r4 edit gave `task1_draws` a sixth column, which
broke A1r's held-out comparison in `validate.py` (shapes 6 against 5); `validate.py` had not been run after that edit.
Fixed mechanically (A1r reads the first five columns); A1r's recorded result is unchanged (FAIL, the same numbers).

Change for students and examiners (A1r4 passed): `tolerances.json` task1 `hidden_time_m` = 1.2, the 2.0 s under
`hidden_time_s_2026_12_21`; `exam.grade_task1` scores the hidden time as |s(t + E) - s(t* + E)| <= hidden_time_m (row
still named `hidden_time_s`, the answer is a time); one sentence in the task statement; examiner text in
@sec-exam-task1-metres and the tables; `validate.py` gains check A1r4 (straight-line known answer, derived value equals
the committed one, judging rates read from the saved arrays) and the figure shows the hidden time in metres flown.
The key, `key_digest.json` and `make_exam.py` are unchanged: the answer and the draw are the same. `exercise.py`
needed no change (it passes `tolerances.json` through to the grader).

Verification (2026-12-22, under `python -W error`, no warnings): `validate.py --smoke` then the full run (13.5 min,
machine load about 60): K1, G1-G4, A1r4, A2-A4, P1-P5 PASS; A1, A1r, A1r2 FAIL as recorded, with their recorded
numbers. A1r4 in the full run: straight line off by 2e-14 m, derived 1.2 m (98.3 %), committed 1.2 m, pilot 98.0 %,
middle guess 5.0 % of k*. `exercise.py --reference`: all agree (task 1's time row in metres flown). `lint_prose` and
`check_snippets` on the chapter: 0 findings, 0 drift.

## 2026-12-22 citation and wording review (no code, tolerance, key, data or result changed)

- "One rule made every number below" was not true: tasks 3, 4 and 5 and the hidden time have rules of their own. Reworded.
- "Each tolerance was written before the secret parts were drawn" left out the hidden time, changed afterwards. Added.
- The six faults of task 4 were called "found visible" by chapter 34. That chapter's results say the intrinsics error never
  met its visibility rule (corrected there the same day). Now: the seven without the bias step.
- GTSAM's missing chart Jacobian is the default build; a compile flag restores it (BetweenFactor.h, 4.2). Added.
- "Two of these deserve a second look" had lost its table; it has a heading now. The ORB-SLAM3 paper's value for
  V1_02 (14 mm, pdf p. 12) is given beside our five runs.

## 2026-12-22 The page is split, task 1's kind is stated, two parts for a person are added; a new draw is due

- Defect: the candidate's page carried the examiner's reasons. The section on the hidden time's tolerance named the kind of
  defect, described the pilot's method and said where it struggles; the pilot's section said what kind of fault it had missed
  in task 4. `results.json` printed task 1's reference scale and ATE (check G1's detail, `p1_scale`, `p1_ate_m`), which are
  two of the graded answers. All of it is in the repository's history.
- Page: those sections, the checks and the disagreements moved to `examiner.qmd` (@sec-examiner), behind a warning. The
  rules name the four public files a candidate leaves closed.
- Task 1: history cannot be unwritten, so the kind is stated and no longer graded (`exam.grade_task1` lost the row). The time and
  the size stay secret. What is lost: naming the kind from the trajectory. Task 4 still asks for a diagnosis from outputs.
- `validate.py`: G1's detail gives differences only; the two values are gone.
- Task 3: one module must be the reader's own, with an independent test, and the command must run again. Task 6: a design
  with an error budget. Both are graded by a person with a rubric. No script bound was added or changed, so no tolerance is
  claimed for them; the pilot has done neither.
- Due before the next push: tasks 1 and 4 drawn again with new secret seeds, once the corrected loop gate of
  `slamkit.faults` (chapter 34) is merged, because task 4's runs are made with it. A1r4's tolerance is a property of the
  generator, not of one draw, and stays.
- Still open: how far the pilot's task 3 result (0.93 of the bound, one run) moves between runs.

## 2026-12-23 T4 registered before its first run: can task 4 be answered on this flight?

Why. Task 4 is to be drawn again, and two of its premises no longer hold. (1) It draws from "the faults chapter 34 found visible, between
m* and 2 m*". By chapter 34's current results that is five faults, not six: the focal-length error is never visible on its ladder, the moving object
needs 80 points and not 20, and with the corrected gate the false loop is visible from 0.1 m. (2) With five labels, blind guessing names 2 of 3 runs in 10.4 %
of cases, above A4's 10 %. And no one had measured whether a solver can name these faults on V1_02_medium; the pilot's 2 of 3 is one draw.

Design (`$SLAM_EXTRA/exam_key/t4_study.py`, kept with the key because it runs the pilot's script).
- Candidates: time offset 5 ms, moving object 80 points, texture 0.3, dropped stream 0.3 s, false loop 0.1 m; each magnitude uniform in m* to 2 m*,
  segment, onset and direction drawn as `make_exam.py` draws them.
- Named by the pilot's script of 2026-12-19, unchanged. Chapter 34's own rule is reported beside it, not judged.
- Derivation, 24 draws per fault (seeds 50000 to 50423): a fault stays in the pool if the pilot names at least half of its draws. Fewer than four
  left: stop, task 4 needs another design.
- The new task: four runs with four different faults from the pool, three named correctly to pass.
- Judging, 24 other draws per fault (seeds 51000 to 51423). PASS if the pilot passes at least 80 % of exams (mean over the equally
  likely fault sets, from its rate per fault) and the better of two blind guessers (independent labels, distinct labels) at most 10 %.

Answerability. If every fault is named at rate p, the exam is passed at 95 % for p = 0.9, 82 % for p = 0.8 and 74 % for p = 0.75. With 120 judging
runs the rate per run has a standard error of 0.03 to 0.04, so p = 0.9 is told from p = 0.75 at about four standard errors. Rates near 0.8 are not
resolved, and a result there is reported as marginal. The guesser: 4.2 % for five faults, 5.1 % for four.

Smoke (one draw per fault, seeds 59000 to 59400), criteria from outside the code: S1 the gap in the dropped run lies between the drawn gap and one
keyframe interval more; S2 the time offset is recovered to 1 ms; S3 `pass_rate` and `guess` equal hand counts (5/16 at p = 1/2; 5 of 120
arrangements).

T4 smoke, first run: FAIL at S2 (0.66 ms read for 8.90 ms injected). Cause found by a test (offsets of 0, 5, 10, 20 ms on five segments of the flight, and
the failing draw beside its clean twin), before anything else was run:
- The criterion was wrong. The feature is not a calibration: chapter 34's P1 measured about half of an offset, and on this flight it is a quarter
  (1.2 to 1.5 ms for 5 ms). In the failing draw the offset also drives the estimator off (ATE 0.55 m against 0.05 m), and what shows is the IMU factor's
  chi^2, 19.5 against 2.0. S2 becomes: every image in the run is stamped earlier by exactly the drawn offset (1 us).
- A code bug: at the start of the flight a 10 ms offset stamps the first image before the first IMU sample; its gyro rate was NaN, the high pass spread it to
  every keyframe, and the offset feature was NaN, which no threshold catches. Fixed in `faults.gyro_at` (nearest sample), with a test. Chapter 34's
  runs gave no such warning, so its numbers do not depend on it. The study now stops on any signature that is not finite.
The design, seeds and pass criterion of T4 are unchanged.

T4 result. Smoke PASS (gap 0.500 s for 0.458 s drawn; stamps earlier by 8.8987 ms for 8.8987; hand counts). Each stage run once.

| fault | named, derivation | named, judging | chapter 34's rule, judging | the pilot's misses, judging |
|---|---:|---:|---:|---|
| time offset | 0.17 | 0.21 | 0.00 | 19 of 19 as a moving object |
| moving object | 0.58 | 0.67 | 0.00 | 5 time offset, 3 false loop |
| texture | 0.96 | 0.96 | 0.96 | 1 false loop |
| dropped stream | 1.00 | 1.00 | 1.00 | |
| false loop | 0.71 | 0.83 | 0.92 | 3 time offset, 1 dropped |

- The time offset leaves the pool (0.17 is below one half). PASS: with the other four the pilot passes 92.8 % of exams (85.9 % on the derivation draws; at
  least 80 % needed), the best blind guess 5.1 % (at most 10 %). Chapter 34's own rule passes 87.8 %.
- What it does not show: how a reader does. And the old task 4, which included the time offset and the focal-length error, asked for labels that its own
  pilot could rarely have given: "2 of 3" was partly luck.
- `tolerances.json`: need 3 of 4, written before the draw. Then tasks 1 and 4 are drawn (`make_exam.py --redraw-tasks-1-and-4`).

## 2026-12-23 Tasks 1 and 4 drawn again; the pilot's task 3 result measured from ten starts

- Drawn once with new secret seeds (`make_exam.py --redraw-tasks-1-and-4`; a second call refuses). The earlier draws stay in the key and their digests in
  `key_digest.json`. The pilot's scripts of 2026-12-19 and 2026-12-21, unchanged, answered both tasks before any label was looked at: task 1 passes on
  every row, task 4 with 3 of 4. Full `validate.py`: the three recorded failures (A1, A1r, A1r2) and no other; no key value appears in `results.json`.
- Task 3: 0.93 of the bound was one run of older code (67.0 mm). Present code, ten starts from 0 to 2.7 s (`t3_spread.py`): 61.1 to 62.6 mm, all within
  72 mm. The window is deterministic, so this is the spread of the start only, not of front-end seeds or of another reader's module.
- Tested the same day and then removed: the examiner page's suggestion that the duration of the outliers separates a time offset from a moving object (below).

## 2026-12-23 A library bug behind T4's time offsets; the study is repeated (registered before the repeat)

- Seen while testing the open sentence above on the practice runs: offsets of 5 to 10 ms gave an IMU chi^2 of 14 to 29, where offsets of exactly 5 and 10 ms gave
  4 and 9. A sweep on one segment: 0 ms, ATE 35 mm; 0.001 ms, 283 mm; 5.0 ms, 59 mm; 5.1 ms, 321 mm. `vio.imu_between` integrated only the samples between the
  two stamps, so a stamp that is not a sample's lost one sample period in every interval, 5 % of the motion. Fixed in `slamkit/vio.py` (commit before this entry).
- Published numbers: EuRoC's images fall on IMU samples and every offset injected in chapters 21 and 34 is a multiple of 5 ms. Window, MSCKF and its covariance on V2_01
  (250 frames, offsets 0, 5, 10 ms) are bit-identical before and after. Only T4's time-offset draws were off the grid. (Corrected later the same day: chapter 34's
  six held-out time-offset runs were off the grid too; see its ledger.)
- So the time offset was dropped from the exam on runs made with a bug. Repeat: the same script, seeds and stages. Expected: the other four faults unchanged
  to the draw (they do not shift stamps). Decided now: the exam as drawn keeps its four faults and T4 is judged on them. If the time offset is now named in at least half of
  its draws, the pages give design and not detectability as the reason it is left out.
- The hint for a reader (outliers away from their peak, or the IMU chi^2, separate the two faults) was perfect on the first runs; it is measured again on the repeat.

Repeat, result. As expected the other four faults are the same to the draw in both stages. The time offset is named in 24 of 24 draws in each stage (0.17 and 0.21 with the
bug). T4 PASS unchanged: the pilot passes 92.8 % of exams, the best guess 5.1 %. The earlier statement that this flight hides a time offset from the pilot's
script was wrong and is withdrawn; both pages are corrected and the draw stands. The sentence on separating offset and moving object by the
duration of their outliers was removed with it, since the script needs no such help.
