# Chapter 25 ledger

One entry per failed check. Numbers below are from the full run of
2026-12-17. The smoke run uses the same stretch for the odometry, loops and graph and gave the same C6, C8 and C9
values; only the pair-based numbers (48 pairs in the full run, 12 in the smoke) differ.

## Answerability: C6 was set without measuring the reference floor (own error)

- What happened: C6 was written to test a covariance of about 0.9 cm and 0.013 deg per step against KITTI ground truth
  without first measuring the ground truth's own step-to-step noise. A prototype run before the checks were fixed
  already held 3D ICP results against ground truth from which the floor could have been estimated
- Earliest point at which the failure was detectable: before the first smoke run (no commits; the prototype's 3D ICP
  comparison)
- Cost: about 1 h (two smoke runs and two diagnosis runs)
- Status: open

## C6: score-surface covariance consistency

- Found: first smoke run. Mean NEES 17.9, median 8.5 over 1599 odometry steps against the threshold [1.5, 6]
- Test that found the cause: chapter 24's 3D point-to-plane ICP on the full scans (no chapter 25 code) as a third
  estimate of the 48 test steps, and a three-cornered hat on the three pairwise differences (post hoc). It attributes
  1.38 cm (x), 1.26 cm (y) and 17 mdeg per step to the ground truth, above the Laplace standard deviations under test
  (median 0.92 cm, 0.83 cm, 12.8 mdeg), and 1.15 cm, 0.88 cm and 14 mdeg to the correlative matcher. Against 3D ICP
  instead of ground truth, the mean NEES on the same pairs is 7.0 (12.5 against ground truth). The hat's ICP variance
  in y came out negative, so its independence assumption does not hold exactly (both matchers read the same scans).
  Found on the way: frames 346 to 360 of the ground truth repeat one step (-0.172 deg, 0.71 m) to 1e-3 deg and 2 mm,
  an interpolation; both matchers disagree with it there
- Cause: the reference's per-step error is as large as the covariance under test, so the check could not decide
  consistency. Residual risk: the hat assumes independent errors, and both matchers read the same scans, so a shared
  scan error is booked to the ground truth
- Effect on the chapter: the covariance is reported as somewhat optimistic, by much less than C6's NEES suggests, and
  not as validated
- Status: open

## C8: loop closures against ground truth

- Found: first smoke run. 16 of 18 candidates accepted, 5 within 0.5 m and 1 deg; errors up to 225 cm and 1.68 deg
- Test that found the cause: every accepted loop re-estimated by 3D point-to-plane ICP on the full Velodyne scans,
  started once from the ground-truth relative pose and once from the correlative result. Both starts converge to the
  same pose, within 0.3 to 5.5 cm of the correlative loop closure (median 2.9 cm) and up to 223 cm from ground truth
- Cause: the KITTI 00 ground truth is not consistent with itself across the two revisits in frames 100 to 1700
  (around 580 against 1370 to 1410, and 100 to 200 against 1540 to 1650), as chapter 28 found at a later revisit.
  C8 measured the reference, not the loop closures
- Status: open

## C9: pose-graph ATE below a third of the odometry's

- Found: first smoke run. ATE RMSE 3.73 m for the odometry, 2.19 m for the pose graph (threshold 1.24 m)
- Test that found the cause: the same graph with every loop edge replaced by the ground-truth relative pose, held
  tight, reaches 2.12 m; with only the 5 loops that agree with ground truth, 2.31 m
- Cause: with loop closures at only two places, the graph cannot remove the odometry's length excess (about 1.6 %)
  and heading drift between them; perfect loop edges do no better than the measured ones. The threshold was not
  reachable on this route
- Status: open

## 2026-12-20 decision: C8 a finding; C6 and C9 retired and replaced by C6r and C9r

I decided on 2026-12-20 (`decisions.json`). C8 is a finding about the KITTI 00 ground truth (evidence above).
C6 and C9 could not pass as written and are replaced by checks registered after the ruling, written in `validate.py`
before their first run, on held-out frames 1700 to 4540 of 00 (only KITTI 00 is on this machine; this chapter had
used frames 100 to 1699). Smoke and full run compute them identically.

C6r: ground-truth floor from a three-cornered hat (correlative matcher, 3D ICP, ground truth) on 100 of 200 evenly
spread steps, mean NEES on the other 100 with that floor added. Result: floor 1.63 cm, 2.81 cm, 123 mdeg per step;
mean NEES 3.12 over 100 steps; PASS. Weakness, stated in full: the floor exceeds the covariance under test (median
Laplace sd about 1 cm and 13 mdeg), in heading by about ten times, so the NEES is dominated by the floor and the pass
says little about the covariance (without the floor the NEES on the same steps is in `results.json`, c6r_nees_noq).
The hat books any error the two matchers share to the ground truth, which lowers the NEES; that risk was declared
before the run. C6r does not validate the covariance.

C9r: the pose graph with the measured loop edges against 100 oracle graphs whose loop edges are the ground-truth
relative poses plus a draw from each edge's own covariance; pass at or below their 95th percentile. Result: 15 loops
accepted of 19 candidates; pose graph 5.42 m, oracle 95th percentile 5.34 m, odometry 6.93 m; FAIL. Rule-8 controls
behaved (unperturbed oracle below, edges turned by 5 deg above). Test that found the cause (scratch script): the
loop closures differ from the ground-truth relative poses by 73 cm median, 105 cm max, against centimetre-level
stated noise; 3D point-to-plane ICP on the full scans, started at the ground-truth relative pose, moves 12 to 87 cm
away from it on the 12 listed loop pairs (frames 2350 to 2440 against 3280 to 3390). The ground truth is inconsistent
at this revisit too, so the oracle's edges carry the reference's error, which the bound does not allow for. Status:
C9r open. Nothing was adjusted after the result.

## 2026-12-22 smoke sizes: 25-b applied, 25-a tried and withdrawn

- 25-b (both runs): `NP = min(24, cpu)` instead of 8. Test: HEAD's script at full size up to the 48-pair stage
  (ring statistics and pair_one), run with 8 and with 24 workers: every value bit-identical except Open3D's ICP
  (o3d_diff, differences up to 4e-14 m), which differs as much between two runs with 8 workers (Open3D's own
  threading), so the worker count changes no result. With SMOKE False the script is otherwise identical to HEAD's.
- 25-a (smoke only, held-out stretch 2300 to 3499 instead of 1700 to 4540) failed its smoke and was reverted; the
  smoke again computes C6r and C9r on the registered stretch. Two failures:
  - C6r flipped PASS -> FAIL (mean NEES 3.12 -> 8.62; the hat's ground-truth floor in heading 123 -> 44 mdeg). Test
    (scratch script on HEAD's own run, held-out 1700 to 4540): of the same 200 C6r steps, the 42 + 42 inside 2300 to
    3499 give floor 30.6 mdeg and NEES 18.8; the 58 + 58 outside give 158 mdeg and NEES 1.97. C6r's pass depends on
    the frames outside the short stretch, where the ground truth and 3D ICP disagree in heading by up to 1.2 deg.
    The plan's premise "N6 = 200 still fits, so the check is unchanged" was wrong: a shorter stretch changes which
    steps the check measures, not only how many.
  - C9r's rule-8 self-test aborted the run: on the short graph, loop edges turned by 5 deg give ATE 1.93 m, below the
    oracle 95th percentile 2.01 m, so C9r cannot detect that error there. The short stretch also held 18 loop
    candidates, not the plan's 20 (HEAD's stretch: 19).
- Measured smoke, NP 8 -> 24 only, both runs side by side (load 15 rising to 26-52; 32 cores, re-pinned to 31 from
  about half way): 1187 s before, 1008 s after (179 s saved). Every check the same verdict (10 pass; C6, C8, C9,
  C9r fail as before); only runtimes and Open3D's c4_med_um (1e-8 um) changed. No warnings.
- Status: 25-a open (a smaller smoke for C6r/C9r needs another design).

## 2026-12-22 Text corrected after a source review (no code, check or result changed)

- "Neither paper shows whether the low-resolution table is a bound at all" was wrong about Hess et al. Their eqs. 15 to 17
  (p. 4) prove the sliding-box bound, which is @eq-bound, and on p. 5 they call Olson's lower-resolution grid an upper
  bound too, only a worse one. The chapter now credits the proof to them. C2's result contradicts their p. 5 remark.
- @eq-dtheta used d_max for the largest range while @eq-csm-score uses d_max for the score's truncation (80 m and 0.6 m).
  The range is now D.
- ICP was said to give "no measure of how sure it is"; chapter 24 reads one from its Hessian. Reworded.
- "The two systems that made 2D LiDAR SLAM practical" had no source; removed.
- `references.bib` points thrun2003occupancy at a path that no longer exists; the file is now `kb/papers/THRUN-2003`.

## 2026-12-22 C6r: why the NEES is 18.8 in frames 2300 to 3499 and 1.97 elsewhere (cause found; C6r's pass unchanged)

- Test: `c6r_cause.py`. C6r's own 200 steps, computed again (reproduces 3.12 pooled, 18.84 and 1.97 by stretch), plus
  the heading change from camera 0 (KLT tracks, essential matrix), which shares no measurement with the scans.
- Cause: the ground truth interpolates through corners. At frame 1956 it is off by 1.19 deg in one step according to the
  matcher, 1.21 according to 3D ICP and 1.13 according to the camera; at 2969 by 0.80, 0.79 and 0.74 deg. Both
  lie in runs where the ground truth repeats its heading step to 0.01 deg (1954 to 1968 and 2965 to 2978). Seven such runs, 76 steps,
  lie in frames 1700 to 4540; 5 of the 200 steps fall in them. RMS matcher minus ground truth: 651 mdeg on those 5, 24 to 27
  mdeg on the other 195.
- Why it looks like two regimes: 1956 is in the half that measures the floor (heading floor 123 mdeg, which hides
  everything), 2969 in the half that measures the NEES. Inside 2300 to 3499 only 2969 is left, and gives a NEES of 643 by itself.
- C6r's pass is an accident of the interleave. With the halves exchanged the mean NEES is 7.60, outside [1.5, 6]. Without
  the interpolated steps it is 5.59 or 3.67 by half, and the two stretches agree (6.4 and 5.0; 4.1 and 3.4). These are
  diagnostics: C6r, its bound and its recorded result are unchanged, and no step was dropped from it.
- Earlier explanation corrected: the 25-a entry above put the difference on "the frames outside the short stretch, where the
  ground truth and 3D ICP disagree in heading by up to 1.2 deg". True, but the culprit is the ground truth, not ICP.
- Consequence outside this chapter: any per-step comparison with KITTI 00's ground truth in a turn can meet these runs.
- Not rerun: the full `validate.py` (43 min on 24 workers, over the budget of this task). The `cr_` values in `results.json` were
  written by the script; `validate.py` now reads them back, and nothing else in it changed.
- Open: a replacement, C6s, is not written.

## 2026-12-25 Timings measured again

- The published times came from before the NumPy code of the matcher became faster. Again with 8 workers and `SLAMFOUNDRY_NATIVE=0`: brute force 18.4 to 1.1 s
  per scan pair, two levels 1.41 to 0.09 s, the whole run 2582 to 309 s. Every other value is the same, and the same four checks fail
- The machine was not idle (load 13 to 20 on 32 threads), so a quiet one may be a little faster
