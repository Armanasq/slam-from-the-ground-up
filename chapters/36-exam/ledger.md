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
