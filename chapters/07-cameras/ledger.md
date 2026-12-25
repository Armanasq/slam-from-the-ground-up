# Chapter 07 ledger

One entry per failed check or self-found error, newest first.

## 2026-12-24 the gross errors below 5 m: found, in part (closes the entry of 2026-12-22)

- `near_stereo.py`, nine predictions in three rounds, each written before its run. The lab's rates come out again first (25.5 and 6.4 %).
- Refuted: slant of the road (33.8 % with the road made flat; a made pair with the road's exact disparity has no gross error), smoothness (26.5 %), block size (26.1, 26.7 %), points on a wrong pixel (N5), a shift of
  the scan or the car's motion during it (N6, N7), roughness of the surface (N9: 67 % on the flattest patches, 343 points).
- Holds: N8. Beside the road the errors in metres at 5 to 7.5 m, judged by 3 px at 3 to 5 m, predict 31.3 %; measured 25.6 %. Only 0.6 % of the near points are road (54 % one bin further out).
- Cost of not looking: two rounds of tests on the matcher, before anyone had drawn the points into the image.
- Open: why the sensors differ by decimetres on hedges and parked cars. The images side with the matcher in 75 % of 1452 gross errors.

## 2026-12-22 self-found error (chapter review): the near-range stereo failure was blamed on the search limit (text corrected, cause open)

- Claim removed: below 5 m "a true match near the limit competes with candidates on one side only". No test backed it.
- Test: KITTI 00, 16 frames (every 300th), same SGBM settings, search range 128, 192 and 256 px, on the pixels right
  of column 260 (reachable by all three). Points with |disparity error| > 3 px, for 128 / 192 / 256: 32.9 / 29.4 /
  30.2 % at 3 to 4 m; 16.9 / 16.3 / 16.0 % at 4 to 5 m. Dropping points more than 10 % behind the nearest Velodyne
  return in an 11 x 11 window (occlusion): 33.9 % and 17.1 % at 128, so occlusion is not the cause either. Not tested:
  the slant of the road inside a 5 x 5 block, the P1/P2 smoothness, the 3-way mode.
- The same run shows the median disparity offset at 0.6 (3-4 m), 0.5 (4-5 m), 0.5 (5-7.5 m) and 0.0 px (10-15 m). A
  constant depth offset would fall as 1/z^2 (3.5 : 2.0 : 1 : 0.25 over those bins), so that candidate fits badly.
- Also corrected: "no unbiased estimator gets below 0.3 %" (the bound is on the covariance, now stated); the cost of a
  wrong focal length (a stretch along the axis, not a change of scale); the front matter promised rectification, which
  the chapter does not teach; OpenCV's 5-iteration error compared with this chapter's measured corner noise.
- Status: the cause below 5 m is open.

## 2026-12-22 smoke size reduced

- Change: smoke only. C4 Monte Carlo 100 calibrations instead of 200; tilt-sweep Monte Carlo 25 per tilt instead of
  100. The full run is unchanged: with SMOKE False the script's syntax tree is identical to the previous commit's.
- Why: the smoke run spent most of its time in these two loops; a smoke run is real in everything but the amount.
- Measured (both smoke runs side by side, load 9 rising to 14-22): 435 s before, 254 s after (181 s saved). Every
  check has the same verdict (Z1, Z2 fail as before; 14 pass). C4's ratio 0.999 became 0.997. The tilt values changed
  as the counts explain: tilt_mc_* is a 25-draw spread now, and tilt_sd_* changed because the tilt geometry is drawn
  from the same generator after C4, which now draws fewer numbers. No warnings.

## 2026-12-20 decision: Z1 a finding, Z2 retired and replaced by Z2r

- Decision (decisions.json): Z1 is a finding about Zhang's paper (the printed geometry cannot give the printed
  accuracy; OpenCV agrees, entry Z1 below). Z2 is retired: its covariance predicts 0.325 % in alpha, above its 0.3 %
  bound (entry Z2 below). Z2r replaces it, written in the docstring before its first run: measured mean error over
  the covariance prediction, 100 trials from a new generator (seed 20261220), band 1 +- 2.5 x 0.756 / sqrt(n).
- Smoke run (2026-12-20): Z2r passed, ratios 0.949, 0.950, 0.955, 1.083 in [0.811, 1.189]; predicted 0.325 %,
  0.330 %, 1.49 px, 0.89 px, the values the Z2 entry's test computed independently. Every other check as before; no
  warnings.
- The text quoted the measured Z2 value where it meant the predicted one ("predicts a mean absolute error of" used
  z10_alpha_pct); it now quotes z2r_pred_alpha. Self-found error in the prose, no number changed.
- Full run (2026-12-20, 35 min on the shared machine, no warnings): Z1 and Z2 failed as before, Z2r passed with the
  smoke's numbers (its generator is its own), every other check passed. exercise.py --reference: all agree.

## 2026-12-17 self-found error: slamfoundry's covariance reported 0 px for an unobservable focal length (fixed)

- Seen in the smoke values: on the 15 parallel views, slamfoundry's standard deviation of fx was 0 px (OpenCV's 0.010 px)
  while fx had drifted from 458.65 to 550.4 px with an RMS as good as the truth's. No check failed; C5 tests the
  singular values, not this number.
- Test that found the cause: on a second set of parallel views the unscaled J^T J has a condition number of 4.3e16,
  past double precision; pinv(J^T J, rcond=1e-15) then drops the near-null direction and gives 0.018 px. The same J
  with unit-norm columns before inverting gives 8061 px, and its scaled singular-value ratio is 4e-7.
- Fix: slamfoundry.camera.covariance scales the columns before the pseudo-inverse; calibrate, C4 and the tilt sweep use
  it; tests/test_camera.py guards it. OpenCV's reported 0.010 px is the same symptom; its source was not read.
- Cost: 15 minutes. Detectable before the run: yes, by testing the covariance on the degenerate case it is meant
  to expose.

## 2026-12-17 Z2 (post hoc): FAIL, open

- Check (written after Z1 failed, labelled post hoc): Zhang's simulation with every t_z divided by 10 gives mean
  relative errors below 0.3 % in alpha and beta and below 2 px in u0 and v0.
- Result (smoke): alpha 0.333 %, beta 0.342 %, u0 1.57 px, v0 0.84 px; no closed-form failures.
- Test that found the cause: the covariance s^2 (J^T J)^-1 at the truth, for this geometry and 0.5 px noise,
  predicts mean absolute errors of 0.325 %, 0.330 %, 1.49 px and 0.89 px (0.798 sigma). The measured errors match it
  within Monte Carlo noise, and C4 shows slamfoundry's spread equals its covariance. The estimator is at its noise floor,
  so the "less than 0.3 %" printed by Zhang cannot be reached in this reading of their geometry; their setup is not
  printed completely enough (units of t, exact pattern spacing) to reproduce it to that precision.
- Status: open. Cost: 10 minutes. Detectable before the run: yes, by computing the covariance first.

## 2026-12-17 Z1: FAIL, open

- Check (written before the first run): Zhang's Sect. 5.1 simulation, planes as printed (t in cm, t_z about 500),
  sigma 0.5 px, 100 trials, mean relative error below 0.3 % in alpha and beta, below 2 px in u0 and v0.
- Result (smoke): alpha 23.6 %, beta 25.6 %, u0 158 px, v0 98 px; the closed form failed in 6 of 100 trials.
- Tests that found the cause: (1) the printed geometry puts the 18 x 25 cm pattern at 5 m, where it covers 45 x 42 px
  of the 512 x 512 image; (2) OpenCV's calibrateCamera, written independently of slamfoundry, on the same geometry
  (zero skew) gives errors of 70 % and 57 % in alpha and beta and 43 px in u0; with t_z divided by 10 (pattern about
  450 px wide) it gives 0.28 %, 0.27 %, 1.4 px and 0.96 px, close to Zhang's printed numbers. The printed t cannot
  produce the printed accuracy. Pre-scaling the pixel coordinates was tested first and changed nothing (58 against
  68 closed-form failures in 1000 trials), which ruled out conditioning of V.
- Code change: the first smoke run stopped with an exception when the closed form returned no K. Those trials are now
  counted and left out of the mean (as Zhang does for their Fig. 3); the thresholds were not touched. Noted in the
  validate.py docstring.
- Status: open
- Cost: about 40 minutes including the solver fix below.

## 2026-12-17 self-found error: the calibration solver did not converge (fixed before any check used it)

- The first slamfoundry.camera.calibrate used scipy's trf method with a sparse Jacobian pattern. scipy then solves the
  trust-region step with LSMR, inexactly, and with tolerances of 1e-14 every solve ran to the 2000-evaluation limit
  (status 0) and stopped short: alpha 1256.9998 against 1257.0047 at convergence in one trial.
- Test: printing nfev and status for three trials. Fix: a dense Jacobian by grouped central differences
  (Calibration.jacobian, checked equal to a column-by-column one to 0.0 relative) and MINPACK's Levenberg-Marquardt,
  which converges in 4 to 8 evaluations. A cap of 200 evaluations bounds near-degenerate solves; the tilt sweep
  records how many hit it (tilt_cap_*).

## 2026-12-17 unit test test_fisheye_undistort_matches_opencv: FAIL, closed by a library change

- The test required Newton undistortion of random TUM-VI pixels to re-distort to 1e-12; the residual was 2.65.
- Test that found the cause: theta solved independently by bisection for 20,000 pixels. Every failing pixel (1410)
  has its ray at 90.0015 deg or more from the axis; the lens reaches about 114 deg; every other pixel agrees with
  cv2.fisheye.undistortPoints to 1e-7 px. Normalised coordinates (z = 1) cannot represent a ray at or beyond 90 deg.
- Change: undistort() returns NaN for those pixels, and a new unproject() returns unit rays at any angle. The test now
  checks the NaN pixels exist and that unproject round-trips every pixel to 1e-8 px. Closed.

## 2026-12-22 rectification derived; checks S1 and S2 added

- The chapter used rectified images and never derived the step (review 07, item 3). The text now derives it, and
  `camera.rectifying_rotations` and `camera.rectify_map` implement it. `undistort_map` is now a call of `rectify_map` with
  no rotation; its output on EuRoC cam0 is bit-identical to before. `vo.euroc_rectify` is untouched and still wraps OpenCV.
- Smoke: S1 rotations and baseline 1.3e-15, maps 0 px; S2 rows equal to 1.2e-10 px. Every older check had its known
  outcome (Z1 and Z2 fail as ruled, the rest pass).
- Prediction for the full run, written before it: S1 and S2 as in the smoke, since neither uses the KITTI frames; every
  value that existed before unchanged, since the new code draws from its own generator.
- Full run (2026-12-23): S1 and S2 pass with the smoke's numbers; no existing value or verdict changed (Z1 and Z2 fail as ruled).
  `exercise.py --reference`: all agree.
