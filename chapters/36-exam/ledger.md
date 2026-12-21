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
source, so after the IMU fix of 2026-12-20 (4b8c1e3) `make_exam.PILOT()` recomputed a run up to 7.5 cm from the one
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
