# Chapter 10 ledger

One entry per failed check or self-found error, newest first.

## 2026-12-24 The calibration question, closed: these flights cannot answer it

- Computed from the stored intervals (`tools/stereo_calib_odometry.json`), nothing was run. Standard error = width of the 95 % interval / 3.92;
  an effect found with 80 % power is 2.80 standard errors
- V2_01 4.5 mm over 2 s, V2_02 16.8, V2_03 21.4, the three pooled 4.3. The same rotation applied to V1_01, where the published
  calibration fits, changes the error by 0.6 mm and by 3.1 at most (end of its interval)
- So the flights are too few: the likely effect needs about 47 times as many, the largest one twice as many. EuRoC has no more of them
- `vo.euroc_rectify` stays as it is. Only other data, or a measure closer to the disparity than odometry, would reopen this

## 2026-12-22 Own error: the calibration's effect on odometry was tested without computing what the test could see

- Question: does the rotation fitted on V2_01's rows improve stereo odometry on V2_02 and V2_03? Script written and its
  criteria fixed before running: `tools/stereo_calib_odometry.py`
- Result: H4 FAIL and P4, the positive control, FAIL. Paired change of the 2 s error, rotation minus published: V2_02 +2.3
  mm (-12.7 to +10.8), V2_03 +5.3 (-8.0 to +22.0), V2_01 +1.0 (-2.3 to +4.1). V1_01 with the wrong rotation: +0.6 (-1.8
  to +3.1). ATE, one run each: V2_01 0.118 to 0.040 m, V2_02 0.472 to 0.432, V2_03 3.32 to 2.95, V1_01 0.144 to 0.281
- The control shows the test cannot see an effect of this size, so H4's FAIL says nothing about the rotation. The ATEs all
  point the same way and are four single runs: suggestive, not evidence
- Own error: the script says "the interval's width is the detectable effect and is printed", which is after the run.
  The interval of the 400-frame smoke, already up to 250 mm wide, was the warning. H2 of `stereo_calib_check.py` had the
  same fault: its expected gain (0.021 px) was computed after it failed. H2r then failed because the simulation behind
  it used independent noise and the real residuals vary from frame to frame
- Spent: about 0.6 h, 3 min of compute, one commit. Earliest detectable: before the first run, by scoring the control alone
- The line stops here. `vo.euroc_rectify` is unchanged. It reopens only with a detectable effect computed first
- The entry below overstated its result; its title and the chapter's text are corrected

## 2026-12-22 EuRoC: one run suggests most of the gap to ORB-SLAM3 is the calibration, not the missing bundle adjustment

- Claim tested: "the gap [on both datasets] is the part of a visual SLAM front end the course has not built yet".
- Cause suspected: `stereo_row_offset` shifts the rows by a constant, but a pitch delta between the cameras also changes
  the disparity by f x y delta, with opposite signs in neighbouring corners.
- Test (scratch, no library change): 8823 SIFT matches from 20 frames of V2_01 (150 to 2050, every 100th), rows only, no
  ground truth. Fit dv/f = -(1 + y^2) wx + x y wy + x wz: 0.215 deg pitch, 0.024 deg roll. Rectifying again with that
  rotation moves the median row difference from -1.73 to +0.04 px (robust spread 0.33 px).
- `stereo_vo` with the lab's settings (n = 1200), same code, ATE after SE(3): published calibration 0.118 m (the value
  `results.json` holds, so the harness is the lab's), corrected 0.0675 m; before the landing 0.0778 and 0.0683 m. The best
  scale to the ground truth goes from 1.019 to 1.009. ORB-SLAM3's median is 0.053 m on the published calibration.
- So 0.050 of the 0.065 m gap goes with the rotation. One sequence, one deterministic run each; V2_02 and V2_03 not run.
- Text corrected. `euroc_rectify` and the results are unchanged; the library fix is open, since chapters
  11, 12, 16 and 20 use the same function.

## 2026-12-22 self-found errors in the text (chapter review, fixed)

- "The baseline-to-depth ratio approximates the parallax angle": only for sideways motion. The angle is (b/z) sin alpha.
  Test: stereo points of 34 KITTI 00 frames (1000 to 4300) with the true direction of motion and b / median z = 0.02 have
  a median parallax of 0.30 deg; 10 % reach 1 deg.
- "The keyframe rule fires as soon as the parallax is barely enough, so most new points lie near the gate": false on KITTI
  00. One frame of motion already gives b / median z >= 0.02 on 97 % of those frames. In `mono_vo` on frames 1000 to 1399
  and 2000 to 2399 the ratio at a keyframe is 0.08 to 0.11 in the median, 0.045 or more in nine of ten, and the inlier
  ratio decides. With the 1 deg gate 15 and 20 % of the new points have a true parallax within 0.23 deg of the gate.
- The mechanism itself, tested for the first time (depth of each new point over its stereo depth, in units of the
  estimated baseline; 4808 to 14649 points per run): 1 deg gate, median 0.973 and 0.971, with 0.84 and 0.90 for true
  parallax 0.5 to 1 deg and 0.98 and 0.94 for 1 to 1.5 deg; 0.25 deg gate, 1.009 and 0.996. One keyframe per 1.44 and
  1.94 m then predicts -1.9 and -1.5 per 100 m of log scale for the 1 deg gate. Measured on those runs: -5.0, and -3.1 and
  -1.5. The direction and the order hold, the value does not, so another cause adds to it (open).
- "The lower gate has the weaker bias" was implied; at theta = g the 0.25 deg gate is the stronger one (0.77 against 0.93
  for 1 px), and it wins only because few of the points lie that low.
- "Within one row (a mask)": the mask is two rows, the one-row limit applies after the Lucas-Kanade refinement.
- The V2 row offset was put down to the dataset's calibration in general; V1_01, V1_03 and MH_01 align with the same file.
- ORB-SLAM's reason for refusing a keyframe below 50 points is good tracking (paper, p. 8), not its bundle adjustment.

## 2026-12-20 decision: V3 is a finding about the devkit

- Decision (decisions.json): V3 records a true fact about the KITTI devkit, not a fault of the course's metric: the
  devkit writes r_err with `%f`, six decimals, for values of 5e-5 to 1e-4 rad/m, and its own file differs from its
  in-memory means by more than the course does (full run 2 entry). V3b (course against the in-memory means) passes.
- Smoke and full runs repeated on 2026-12-20 with the cached ORB-SLAM3 outputs (ORB-SLAM3 not rerun): smoke failed D1
  and S2 as before (300 frames hold no answer), full run failed only V3 with the same numbers (r 1.1e-4), no
  warnings in the VO runs. exercise.py --reference: all agree. No check or threshold changed.

## 2026-12-17 full run 4: same outcome as run 3 (figures only changed)

- Figure changes (parallax range, legend placement, video axes); every check and number as in run 3. 14.5 min in
  all on the shared machine (load about 35 from other jobs).

## 2026-12-17 full run 3: V3 failed as in run 2; V3b passed (V3 open)

- Every number repeated run 2 exactly (the runs are deterministic). V3 1.1e-4 (fail), V3b 4.3e-5 (pass); the
  devkit's file against its own in-memory means on the course's trajectory: 6.8e-5. 11.0 min for the parallel jobs,
  12.2 min in all, on a machine shared with other jobs.

## 2026-12-17 full run 2: V3 failed on the rotation error (open; the check stands as written)

- V3 measured a relative difference of 1.1e-4 between the mean KITTI rotation error of `eval.kitti_segment_errors`
  and the mean of the devkit's output file, against a limit of 1e-4 (translation 5.5e-6, segment counts equal,
  3283). Every other check passed, D1 and S2 included; M1 was reached (ratios 1.8 and 2.2).
- Test (scratch `diag_v3.py`, ORB-SLAM3 stereo run_01 on KITTI 00): the devkit's own output file differs from the
  means it computes in memory (printed by `tools/kitti_devkit/driver.cpp` with nine decimals) by 9.4e-5. The devkit
  computes `rotationError` in single precision and writes r_err with `%f`, six decimals, for values of 5e-5 to 1e-4
  rad/m. slamfoundry against the in-memory means: 4.9e-5; a single-precision copy of the devkit's formula against
  slamfoundry: 1.2e-5. Cause: the output format, not slamfoundry.
- Added V3b (post hoc): slamfoundry against the devkit's in-memory means, 1e-4. V3 unchanged. Full run 3 repeated
  everything with V3b and two figure changes (legend placement, scale against distance).

## 2026-12-17 full run 1: stopped (no result used)

- Stopped by hand after the unit-test fix to `two_view_init` below, because the forked jobs had loaded the old
  library. Smoke run 2 was run on the fixed library before full run 2.

## 2026-12-17 smoke runs 1 and 2: D1 and S2 failed (open; the checks stand as written)

- Smoke run 1 (KITTI and EuRoC frames 0 to 299, "held-out" meaning segments from frame 100): D1 measured 2.63 %
  (20 m cap), 2.00 % (40 m cap), 2.31 % (uncapped) against the ordering 20 m > 40 m > uncapped. S2 gave NaN for both
  gates. Smoke run 2, after the library fix below, gave the same numbers for every stereo check and the same two
  failures.
- Test for D1 (scratch `diag_d1.py`): two runs of the same configuration give identical poses (largest difference
  0), so there is no run-to-run noise to blame. The held-out part of the smoke set is 132 m of path, six overlapping
  100 m segments, about one independent segment. On it the 40 m cap is better than no cap on five of the six
  segments (paired differences +0.02 to -0.61 points), and on the dev segments of the same 300 frames too (0.64 %
  against 0.95 %). Cause: on frames 0 to 299 capping at 40 m really does help; D1 is a claim about the whole held-out
  stretch, which the smoke set does not contain.
- Test for S2 (scratch `diag_s2.py`): with the 1 deg gate the monocular run on frames 0 to 299 has segments 0 to
  137 (101 m), two of two frames and 235 to 299 (52 m); with 0.25 deg one segment 0 to 299. No segment starts at
  frame 100 or later and runs 100 m, so the held-out set is empty and the median is NaN.
- Own error: the smoke subset's held-out stretch was never checked for answerability before the
  checks were written. Detectable before the first smoke run from the ground truth alone (path length of frames 100
  to 299). Cost: about 0.3 h, no commits. The checks were not changed; the full run is the test of D1 and S2.
- Warning found in smoke run 1: "Mean of empty slice" in the segment-error figure, from segment lengths that the
  300-frame set does not reach. The figure code now writes NaN for an empty length (no check involved).

## 2026-12-17 unit test: the homography branch of the monocular initialisation chose the wrong plane (fixed)

- `tests/test_vo.py::test_two_view_init_picks_e_for_a_scene_and_h_for_a_plane` (synthetic road plane, 400 points,
  0.3 px noise) returned a rotation 35.2 deg from the truth. Test: of the four decompositions of $H$, the wrong one
  had 400 points in front of both cameras and the right one 396. Cause: the twofold ambiguity of a plane seen from two
  views; counting points in front cannot separate the two solutions, which explain the plane equally well
  (Mur-Artal et al. 2015, pdf p. 7, describe it and refuse to initialise without a clear winner).
- Fix in `slamfoundry/vo.py::two_view_init`: count points in front with reprojection error below 2 px and return no pose
  when the second best count is at least 0.75 of the best (ORB-SLAM3 v1.0, `TwoViewReconstruction.cc` line 725). A
  first version also required 1 deg parallax in the count; that favoured the wrong solution (its translation is
  sideways, so it has more parallax) and was removed. The test now expects no initialisation on the plane.
- Found after the first full run had started; that run was stopped and both smoke and full runs repeated.

## 2026-12-17 prototype (before validate.py): self-found errors and findings

- Seen before M1 was written: prototype scores of the course VO on KITTI frames 0 to 999 and all of EuRoC V2_01
  (declared in the pre-registration in `validate.py`).
- EuRoC rectification: zero stereo matches at first. Test: after `cv2.stereoRectify` the rows of matched points
  differ by a constant -1.6 to -1.7 px (regression dv = -1.698 + 0.00034 u - 0.00198 v px). Rectifying a synthetic
  scene with the same calibration leaves 0.016 px, so the code is right and the offset comes from the dataset's
  extrinsics (about 0.22 deg about the baseline). Handled by measuring the offset on the first pair (`row_offset`).
- EuRoC V2_01: the trajectory diverged, with overflow warnings, after repeated lost frames while the vehicle lands
  on the mattress (frames from about 2172). Cause: the constant-velocity prediction was extrapolated again and again
  from a failing tracker. Fix: after a lost frame the velocity is reset; a frame needs 30 inliers to count as tracked.
- Monocular: $R_H$ was 1 on every pair. Cause: $F$ built as $K^{-1} E K^{-1 T}$ instead of $K^{-T} E K^{-1}$ (a
  transpose). Fixed; a 20 px flow threshold for initialisation was then dropped because it blocked initialisation on
  slow stretches (the 100-point triangulation test decides instead).
- `match()` raised IndexError on an empty set of candidates; guarded.
- ORB-SLAM3 v1.0 with the shipped `Stereo/KITTI00-02.yaml`: aborts with "Viewer.ViewpointY parameter must be a real
  number", and after that is fixed, segfaults (exit -11) while printing the settings of a "Rectified" camera
  (`Settings.cc` line 562, `originalCalib2_` null). Worked around by a settings copy in the legacy format
  (`run_orbslam3.py::legacy_rectified`); the ORB-SLAM3 tree was not modified.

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

## 2026-12-25 Two views of a camera with fx not equal to fy were normalised wrongly (library fault, no number here changes)

- `two_view_init` and `triangulate_pair` divided both coordinates of image 1 by fx and both of image 2 by fy. With exact pixels and TUM fr3's focal
  lengths (535.4 and 539.2 px) the direction of motion was up to 5 deg off, and points 4 to 12 m away moved by 12 cm in the median
- Not seen because every use in the book has fx = fy: KITTI, and synthetic cameras made like it. The tests used KITTI's matrix too
- Repaired, with a test on fr3's matrix and exact pixels. For fx = fy the arithmetic is the same to the last bit
