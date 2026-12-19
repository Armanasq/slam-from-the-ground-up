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
