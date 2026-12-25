# Chapter 03 ledger

## G3 GTSAM agrees after the tangent swap (smoke, 2026-12-17)

What failed: Rot3 Logmap, Pose3 Logmap and Pose3 LogmapDerivative differed from slamfoundry by up to 2e-4 against a
1e-9 bound. Expmap, ExpmapDerivative and AdjointMap agreed to 3e-12 or better.

Test that found the cause: rotations built by scipy from a known rotation vector at pi - d. For d = 0.03, GTSAM's
Rot3.Logmap misses the known vector by 5.2e-4 rad; slamfoundry.lie.log_so3 and scipy both recover it to 1e-15. Split by
angle, over 300 random poses each: below pi - 0.04 every GTSAM log agrees with slamfoundry to 9e-12; within 0.04 of pi
the differences reach 1.7e-3. The disagreement is GTSAM 4.2's near-pi branch of the rotation log (it switches when
trace + 1 < 1e-3, that is within about 0.032 rad of pi), and slamfoundry is the one that matches the known answer.
The check compared against GTSAM over [1e-3, pi - 1e-3] and is not changed. Post hoc check P4 records the split.

Status: open

## P2 small-angle threshold of the SE(3) Jacobian (smoke, 2026-12-17)

What failed: the prediction. With the series threshold set to 1e-8 rad, the largest error of jr_se3 was 3.5e-9,
not the predicted 1e-4 or more.

Test that found the cause: evaluating the numerator 1 - t^2/2 - cos t in float64 for t = 1e-2 ... 1e-8. For
t <= 1e-4 it is exactly zero: 1 - t^2/2 and cos t are both correctly rounded to the same double, so their rounding
errors cancel instead of adding. The prediction assumed independent rounding errors of size eps in the numerator,
which would have given eps / t^2. With a zero numerator the error is the dropped term itself, D t^2 ~ t^2 / 24,
at most 4e-10 at 1e-4, and the (t - sin t) / t^3 term gives t / 6 = 1.7e-9 at 1e-8. The check is not changed.
Post hoc check P3 measures a formula where the same threshold does fail: the SE(3) log written with
(1 - cos t) in a denominator.

Status: open

## U4 tangent coverage at the high level (smoke, 2026-12-17)

What failed: at 20 mrad per frame over 1000 frames (end heading sd 36 deg) the 95 % region of the first-order tangent
Gaussian held 0.917 of the Monte Carlo end poses, outside 0.95 +- 0.02. The coverage falls steadily with the noise
(0.954 at 1 mrad, 0.941 at 10, 0.927 at 14), so it is not chance.

Test that found the cause: at 20 mrad, the Monte Carlo tangent vectors were compared with the first-order Gaussian
moment by moment. Their means are within 0.01 sd of zero and their variances within 7 % of the first-order ones
(ratios 0.93, 0.98, 0.97), so the covariance is right. With the Monte Carlo's own mean and covariance the 95 % region
still holds only 0.936, and the along-track component has excess kurtosis 0.53 (standard error about 0.08 for
4000 samples). Without the translation noise the numbers are the same (0.921 and 0.942). The cause is the shape: at
this heading noise the end pose is not Gaussian in exponential coordinates either, only closer to it than in
Cartesian coordinates. The prediction (within 0.02) was too optimistic; it is not changed. Post hoc check P5 records
the test.

Status: open

## U5 Cartesian coverage at the high level is off (full run, 2026-12-17)

What failed: on the full sequence the high level is 10 mrad per frame (end heading sd 38.5 deg), and the Cartesian 95 %
ellipse held 0.943 of the end poses, not off by 0.03 or more as predicted. In the smoke run (1000 frames, 20 mrad) it
held 0.882.

Test that found the cause: one Monte Carlo pass at 10 mrad (4000 runs, another seed) scored both Gaussians at every
500th frame along the route. The Cartesian coverage swings with the place: 0.929, 0.919, 0.923, 0.815, 0.943, 0.927,
0.949, 0.845, 0.936 and 0.950 at the last frame, and the offset of the Monte Carlo mean from the ellipse centre swings
with it, from 0.11 to 0.97 sd. The tangent coverage stays between 0.932 and 0.943 and its mean offset below 0.03 sd at
every one of those frames. KITTI 00's last frame, near where the route started, is one of the places where the
Cartesian ellipse happens to look right; the prediction tested a single pose. The check is not changed. Post hoc
check P6 repeats the test inside the lab, every 100 frames.

Status: open

## P5 (post hoc) at the high level the covariance is right and the shape is not Gaussian (full run, 2026-12-17)

What failed: P5 was written from the smoke run's cause (20 mrad, 1000 frames: right covariance, wrong shape). On the
full run at 10 mrad the tangent vectors' own Gaussian holds 0.950, and the Monte Carlo variances are 1.05 to 1.07 times
the first-order ones, so there the 1.4 % shortfall of the tangent coverage comes mostly from a first-order covariance
that is a few percent small, not from the shape.

Test that found the cause: the same check's numbers, and the along-route test above, where the tangent variance
ratios vary from 0.96 to 1.07 between frames while the coverage stays 0.93 to 0.94. Which of the two causes dominates
depends on the noise level and the place; both are small at 10 mrad. A post hoc check that generalised from one run
was itself a mistake of the kind it was written to record.

Status: open

## P6 (post hoc) along the route the Cartesian coverage depends on the place, the tangent one does not (smoke, 2026-12-17)

What failed: P6 was written from the full run's along-route test at 10 mrad. The smoke run's high level is 20 mrad over
1000 frames, and there the tangent coverage also varies with the place, from 0.712 to 0.946 (Cartesian 0.479 to
0.929), so the Cartesian spread is not twice the tangent one.

Test that found the cause: at frame 100 of the smoke run (end heading sd 11.5 deg) the tangent Gaussian holds 0.712.
Its three component standard deviations match the Monte Carlo (rho_x 9.09 against 9.22 m, rho_z 2.10 against 2.22 m,
theta_y 0.200 against 0.202 rad) and its mean is not offset, but its principal axes do not: first-order 0.110, 0.206
and 9.33, Monte Carlo 0.111, 0.568 and 9.47. In the direction with sd 0.206 m the first-order effects of the heading
errors cancel and only translation noise is left; the second-order heading terms do not cancel and nearly triple the
width. A 3-D Mahalanobis test is dominated by its thinnest axes, so a small absolute error there sinks the coverage.
The check is not changed.

Status: open

## 2026-12-20 decision: G3 a finding; P2, U5, P5 retired and replaced

- G3 ruled a finding: GTSAM 4.2's Rot3::Logmap near-pi branch misses a known vector at pi - 0.03 by 5e-4 rad
  (p4_gtsam_known; the triage note's 7.9e-6 does not match this chapter's measurement), and agrees to 1e-12 below
  pi - 0.04 (P4).
- P2r (replaces P2), written before it ran: with the 1e-8 threshold, J_wrong - J_ref must equal
  sum_k (c_k closed form in float64 - c_k series) M_k to 1e-14, on 80 angles 10^-8.95 to 10^-1.05 and direction seed 31.
  Result (smoke and full identical): FAIL, measured minus predicted up to 3.5e-9 (largest error 3.4e-9 at 1.1e-8 rad).
  Test that found the cause (smoke, before the full run): split at the threshold, the residual is 3.5e-9 on the 10
  angles below 1e-8 rad and 2.7e-16 on the 70 at or above it. Below the threshold the code under test uses the series,
  as it should, and my prediction still used the closed forms: the grid I registered reached below the regime the
  check's sentence names. My design error; P2r is not changed and stays open. Cost: 20 minutes. Detectable before the
  run: yes, by comparing the grid's lower end with the threshold.
- U5r (replaces U5): fixed 10 mrad, whole route in both runs, seed 3000, 45 poses at frames 50 + 100k; lowest Cartesian
  coverage must fall below 0.95 - z SE (Bonferroni, z = 3.69, bound 0.937) and below the lowest tangent coverage.
  Full: 0.796 at frame 1950, lowest tangent 0.926. PASS (smoke identical by design).
- P5r (replaces P5), one claim per level on fixed frames, seeds 4020 and 4010: (a) 20 mrad, 1000 frames, own-Gaussian
  tangent coverage 0.9390 < 0.9397, a margin of 0.0007, i.e. 0.2 SE; (b) 10 mrad, all frames, own coverage 0.9460
  (0.95 +- 0.0103) and largest variance ratio 1.082 > 1.067. PASS. Claim (a) passed by less than a quarter of a standard
  error, so another seed could fail it; the text should not lean on it.

## 2026-12-22 review: two statements corrected (no code or result changed)

- "Monocular SLAM estimates poses in Sim(3)": tracking and bundle adjustment estimate SE(3); similarities enter at the
  loop closure (Strasdat et al. 2010, pdf p. 6; ORB-SLAM, pdf p. 4).
- The sentence credited to Barfoot, pdf p. 304, said "without singularities"; that page says "both globally and
  uniquely". The singularity statement is on pdf p. 262, now cited beside it.

## 2026-12-23 review item 4: the log's jump at pi is taught (text and one worked example, no lab code or result changed)

- The jump was stated only in the module docstring, and "Where the numbers go wrong" treated rounding as the main trouble. New section
  @sec-log-jump: why every single-valued log jumps, what it does to a residual and its gradient, and a ten-step turn whose closure pulls the
  wrong way. The hand values (70.55 and 37.82 deg) and the printed output come from the block on the page, run with `slamfoundry.lie`.
