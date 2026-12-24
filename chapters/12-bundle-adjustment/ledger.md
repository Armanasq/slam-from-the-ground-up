# Chapter 12 ledger

One entry per failed check or self-found error, newest first.

## 2026-12-25 `ba.gauge_fix` could hold a coordinate that the scale does not move

- Found by planting faults in the library and seeing which ones the tests missed. The function took camera 1's distance from the world's origin instead of from camera 0
- Known answer: two cameras 1 m apart. With camera 0 at 5 m or 100 m from the origin the solve returned 0.0097 m with `converged=True`; after the repair 0.97 to 1.0 m.
  Tests in `tests/test_ba.py`
- What it did to this chapter: every synthetic scene and problem 16 held another coordinate. No minimum, sigma or comparison with GTSAM changed. Problem 16 with the
  gauge held needs 21 iterations instead of 30 and is still the slowest of the three
- K3 now passes: 136 mm against 114 mm, before 435 mm against 460 mm. The free solutions are the same (K3b still 63 mm and 34 mm); the reference moved from 452 mm to 122 mm.
  So the verdict followed the reference, which is why K3 was retired. It stays retired and K3r, which does not depend on the reference, stays in its place
- Timings: this run shared the machine with other jobs and took twice as long, so the chapter keeps the timings and the T1 result of the run of 23 December, when nothing
  else was running. `bal_sec_*` in `results.json` are from the loaded run and are not used in the text

## 2026-12-22 review: five text errors corrected (no code, check or result changed)

- K2r's rounding bound was printed as broken LaTeX (`$marepsilon$`, `vert`, a tab in `\text` and `\top`): Python
  escape sequences eaten when the paragraph was written by a script. Restored from the docstring of `validate.py`.
  Chapter 31 has the same damage at its lines 191 to 193.
- "The gradient and the Hessian are flat along the gauge" was stated for any Hessian. It holds at every state for
  J^T J (J G = 0). For the full second derivative it holds where the gradient is zero: (x^2 + y^2)/2 under rotation
  has the identity as Hessian, so H G = G. The solver uses J^T J, so nothing downstream changes.
- ORB-SLAM's 95 % chi-square threshold on PDF page 6 belongs to its homography/fundamental initialisation, not to match
  rejection. The bound in bundle adjustment is in the ORB-SLAM3 code and is now cited there.
- The caption of the BAL figure said the run with nothing held ends when its factorisation fails. K4 and the entry of
  17 December say it ends on its step test. The text now also says what the figure shows: the held gauge took the most
  iterations, and GTSAM's graph holds nothing either.
- "Its BAL reader parses in single precision" holds for GTSAM 4.2, not for the development version of 2026-12-19.

## 2026-12-20 decision: K2, K3, K4, K5 retired; K2r, K3r, K4r, K5r registered and run

- Decision (2026-12-20): all four retired (`decisions.json`); `results.json` keeps them as measured. The
  replacements were written into the docstring before their first run, on data declared there and not used before:
  synthetic scenes with seeds 1000 to 1009 (K2r, K3r), BAL problem-21-11315 (Trafalgar), fetched for K4r on 2026-12-20
  into `$SLAM_EXTRA/bal` with its sha256 in `SOURCE.yaml` and not opened before (K4r), and a KITTI 00 window from a
  separate run over frames 2000 to 2199, keyframe 30 (K5r).
- Self-found during the first smoke of the replacements: K2r's own test, meant to fail, passed. The must-fail step
  carried a gauge component of 1e-6 of its length and came out at 0.66 of the floor: the worst-case rounding bounds put
  the floor near 1e-6 of the step on seed 0. The run stopped at that assertion, before any held-out scene was solved.
  The must-fail case was changed to 1e-4 (73 times the floor) and the docstring says what K2r cannot resolve: a gauge
  part below about 1e-6 of the step (the retired K2 asked for 1e-8). No bound was changed.
- Smoke (second run): K2r PASS (worst 3.3e-6 of the floor over 168 steps), K3r PASS (Marquardt further in 10 of 10,
  medians 77 mm and 29 mm), K4r PASS (7 of 189 eigenvalues at or below the floor 2.2e-10, all within 2e-15 of zero
  relative to the largest, the eighth 2e-5; Gauss-Newton failed to factorise, reported), K5r PASS (4311 of 4371 points
  kept, 3.9e-6 mm RMS and camera centres 2.3e-6 mm against 0.62 mm). The smoke failed K2, K3, K5 as before.
- Full run (load average 100 to 800 from other jobs on 32 cores): K2r, K3r, K4r, K5r PASS with the same
  numbers as the smoke (the same data in both). K2, K3, K4, K5 failed as before. B1, B2, E1, KB0, W1 pass as before.
- New failure, open: T1 failed in this full run, Schur slope 1.31 against 1.3 (sparse 2.11, dense 2.91, ratio 54).
  The same mechanism as smoke run 5 (single-shot timings at the largest sizes under load, tested there with three
  alone runs at slopes 0.95 to 0.99), but no isolated repeat was possible today: the machine never fell below a load
  average of about 90. The check is unchanged. A rerun on an idle machine, or T1 timed as best of
  N with the load recorded (rule 9), would separate load from scaling.

## 2026-12-17 smoke runs 6 and 7, full runs 3 and 4: figure-only changes (KITTI legend placement)

- The code changed only in the KITTI figure's right panel (legend and y range). Smoke runs 6 and 7: the same
  outcomes as smoke runs 1 to 4 (K2, K3, K5 failed; causes below). Full run 3: every check and every number other
  than timings equal to full run 2, except the BAL B1 relative cost difference (2e-16 in run 2, 2e-15 in run 3, both
  far inside the check). Run 3 took about 18 min against 9.9 min, at a load average near 25 from other jobs.
  Full run 4 (legend moved to the lower right): every check and number equal to run 3 except timings; about 14 min.

## 2026-12-17 full run 2: K2, K3, K4, K5 failed (open; the checks stand as written)

- Same code as smoke run 5 plus the reporting job on problem 49 (values b49_*, not checked). Every check and every
  number other than timings equal to full run 1. 9.9 min. Failed: K2, K3, K5 as in the smoke runs, and K4 below.
  Passed: B1 (BAL problem 16 against GTSAM, 2e-16), KB0, KITTI B1 (held-out 1.59 % to 1.14 %, gain 0.45 points),
  B2 (59 % of the gap to ORB-SLAM3 closed), E1 (EuRoC 0.118 m to 0.049 m), T1 (Schur slope 1.00).

## 2026-12-17 full run 1: K4 failed (open); superseded by run 2 for the b49_* values only

- K4 (post hoc, written from the prototype on problem 49): on problem 16 the run with nothing held ended by its step
  test after 16 iterations at mu 6e+02 (the last accepted mu about 1e-9), not with a failed factorisation; cost
  18033.9035, the gauge-held minimum.
- Test (scratch `ch12-dbg/k4.py`, `k4b.py`): continued with the stopping tests off, problem 16 still never fails to
  factorise (mu rises to 2e30 instead). The seven smallest eigenvalues of the damped, Jacobi-scaled S at the free
  solution are proportional to mu: problem 16 gives 1.5e-11 to 5.5e-11 at mu = 9.8e-12, all positive; problem 49
  gives -1.2e-9 at mu = 1.7e-11. Cause: the gauge eigenvalues come only from the damping, and whether the
  factorisation fails depends on how far mu falls before the step test stops the run, relative to the rounding level
  of S, which differs between the problems. K4's claim does not hold in general; the check stays failed.
- The other checks: as in full run 2.

## 2026-12-17 smoke run 5: T1 failed under load (open; the check stands as written)

- T1 measured a Schur slope of 1.33 against a limit of 1.3 (dense/Schur ratio 19). This run started while full run 1
  of the same script was still running, so two copies of the job pool (16 processes) shared the machine with other
  jobs; one Schur solve at 2400 points took 549 ms against 137 ms in smoke run 3.
- Test (scratch `ch12-dbg/t1.py`): the same T1 timing repeated three times alone, at a load average of 14: slopes
  0.99, 0.96, 0.95, and 49 to 53 ms at 2400 points. Cause: timing noise from load on single-shot timings at the two
  largest sizes. The check is unchanged; full run 2 was started only after full run 1 had finished.

## 2026-12-17 smoke runs 1 to 4: K2, K3 and K5 failed (open; the checks stand as written)

- Smoke run 1 stopped on an index error in the script (the full-solve mask had 9 P entries for the points instead of
  3 P); no check was affected. Smoke runs 2 to 4 gave the same three failures; runs 3 and 4 added the post hoc checks
  below and changed figures only.
- K2 (limit 1e-8): worst |G^T D dx| / (|G| |D dx|) = 1.0e-3 over 17 steps. Test (scratch `ch12-dbg/k2.py`, `k2b.py`):
  at the start G is exact (|HG| / |H| = 8e-16, |G^T g| / (|G| |g|) = 5e-18). Each step solves (H + mu D) dx = -g to
  1e-15, and its gauge part equals the gauge part of the computed gradient divided by mu: mu |G^T D dx| / |G^T g| =
  1.000 at the last steps. The ratio is 1e-14 to 1e-13 while the steps are long and grows as the steps shrink
  (dx 4e-10 at the last Levenberg step). Cause: the check normalised by |D dx|, which goes to zero while the rounding
  of g does not; the identity itself holds. Recorded as values k2_*_big and k2_*_last_ratio; no post hoc check.
- K3 (prediction: Marquardt's map drifts further than Levenberg's from the gauge-fixed map): 435 mm against 460 mm.
  Test (scratch `ch12-dbg/k3.py`): the gauge-fixed map's own copy nearest the start (similarity fit of it to the start's
  points) is 452 mm from it, so both free maps are about that far from it whatever they do. From that copy, Levenberg's
  map is 34 mm away and Marquardt's 63 mm. Cause: the check measured the difference between two gauge choices, not
  drift. Added K3b (post hoc), the same comparison from the copy nearest the start.
- K5 (limit 1 mm): the free and held solutions of one KITTI window differ by 2.54 mm RMS after the SE(3) fit, at the
  same cost (2e-15). Test (scratch `ch12-dbg/k5.py`, `k5b.py`): H with the oldest keyframe held is singular; 163 of the
  4317 points are seen in the window only once and without a right image (2 rows; their V block has a zero eigenvalue).
  Their RMS difference is 10.9 mm; refitting on the other points gives 1.3e-7 m. Cause: points with a free depth, a
  null direction other than the gauge, which the damping fills with different values in the two runs. Added K5b
  (post hoc), K5 without the points of fewer than 3 rows.

## 2026-12-17 prototype (before validate.py existed): self-found errors

- BAL Jacobian sign: the prototype's derivative of p = -P_xy / P_z with respect to P_z was +P_xy / P_z^2 instead of
  -p / P_z. A central-difference check of every column (J1's method) showed the rotation columns wrong; fixed in
  `ba.bal_blocks` before any result was used. J1 now covers the BAL camera.
- Over-fixed gauge on BAL: holding all 9 parameters of camera 0 (focal length and distortion included) gave a cost of
  13713.2 on problem 49 against 13308.4 with the pose and one scale coordinate held; the first run against GTSAM was
  therefore not like for like. `ba.gauge_fix` holds the gauge only. Values b49_overfix and b49_gaugefix.
- `ba.solve` read the step `dx` before assignment when the first factorisation failed (UnboundLocalError). Fixed in
  `ba.solve`. The same pattern is in `slamkit.opt.solve` (`hist["converged"] = bool(np.linalg.norm(dx) <= dx_tol)`
  after a failed first try); not edited here, reported for a fix in one place.
- GTSAM 4.2 on BAL, found while comparing: its BAL reader parses in single precision (relative differences of 4e-8
  from the file's doubles), `GeneralSFMFactor` gives a point behind the camera zero error, and its default LM moved
  points behind the cameras on problem 49. The comparison builds the graph from our doubles, drops the 31
  behind-camera observations first and checks cheirality (B1).

## 2026-12-22 the newest-descriptor rule while tracking: kept, and said in the text (no code, check or number changed)

- The rule: a map point takes the descriptor of the last keyframe that tracked it. It loses the descriptor of the first pass,
  which costs relocalisation and loop search (chapter 16, `descriptor_policy`)
- Decision: not changed here. Neither this chapter's odometry nor its bundle adjustment ever matches against an old part of the
  map, which is the only place the rule was shown to do harm. Chapter 16's full run measured both rules in the
  configuration without loops: KITTI 00 segment error 1.12 % (newest) and 1.14 % (representative), a difference ten times below
  the resolution floor of 0.2 points; ATE 8.74 and 7.04 m, one run each; EuRoC V2_01 ATE 0.049 and 0.064 m, inside
  that sequence's spread between runs
- Changing it would also remove the reference of chapter 16's check B0r, which asks the system to reproduce chapter 12's
  odometry to 1e-9 m
- The text now tells the reader where the rule is met and where it stops being harmless

## 2026-12-23 full run on an idle machine: T1 passes

Load 2.4 before, 1.9 after, 5.9 min (63.9 min on the loaded machine). Slopes: Schur 0.95 (at most 1.3), dense 2.63 (at least 2), dense over Schur 57. The criterion is unchanged. Only timings
and T1's verdict differ from the run of 2026-12-20.
