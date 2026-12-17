# Ledger

Failed checks, errors and corrections, newest first. Each entry: what failed, the test that found its cause, what
changed, and who may close it. Only the owner can waive a failed pre-registered check.

## 2026-12-17 chapter 02: S1, S4, S6b FAIL, open; S2 FAIL, closed by a library fix

All four failed in the smoke run; each cause was found by a test before anything was changed.

- S2 (one-frame RPE must equal the injected 0.01 deg drift to 1e-9 rad): error 2.2e-9 rad. Test: the chained poses
  stay orthogonal to 3e-13, and the same angles computed with atan2 have error 9.2e-17, so the cause was
  `slamkit.pose.rotation_angle` using arccos of the trace, which is ill-conditioned near zero. Fixed in the library,
  with a regression test; the criterion was not touched. Closed.
- S1 (SE(3) alignment of a half-scale copy must leave ATE > 100 m): 69.4 m in the smoke run, 96.8 m in the full run.
  Test: the residual equals half the RMS radius of the centred positions to 1e-6 (hand calculation). My 100 m bound
  was a guess, not derived, and was wrong for the full sequence too. Post hoc check P1 records the hand value.
- S4 (the ATE-minimising association offset must be -0.30 s within 0.01 s): -0.33 s (smoke), -0.27 s (full). Test:
  ATE is zero to 1e-13 for every offset from -0.33 to -0.27 s, because association with max_dt = 0.03 s pairs the same
  frames across a plateau 2 max_dt wide, and the search returns an end of it. At the plateau edge only 2304 of 4541
  frames are matched. Post hoc check P4 records the plateau.
- S6b (after the lever-arm correction T_RB = T_RS T_BS^-1, Vicon must match ground truth to ATE < 10 mm): 72.0 mm.
  Tests: both directions of T_BS leave about 4 deg and 65 mm; the implied marker-to-body transform is not constant
  (translation spread 3 to 5 cm); a wide offset scan finds the minimum at +0.215 s, where ATE is 3.2 mm after SE(3)
  alignment and 6.9 mm without alignment, with a remaining median rotation difference of 3.35 deg. The ground-truth
  file describes itself as a batch solution "including time offset estimation". My hypothesis that the lever arm was
  the only difference was false; this is a finding, and the chapter teaches it.
- Later lead on S6b (chapter 22, 2026-12-17): fitting a spline to the Vicon poses and predicting the gyroscope
  suggests the rotation in EuRoC's `vicon0/sensor.yaml` is off by about 3.3 to 3.7 deg, the size of the 3.35 deg left
  here. Not yet tested as an explanation of S6b on chapter 02's own data; S6b stays open.
- Open: S1, S4 and S6b stay failed as written. The owner may waive them and accept P1, P4 and the S6 offset scan, or
  ask for new criteria.
- Cost: about 30 minutes. Detectable before the run: S1 and S4 yes, by deriving the bound and by reasoning about
  max_dt; S6b only by running it.

## 2026-12-17 chapter 01, K4 gravity check: FAIL, open

- Criterion (written before the run): over the first second in which ground-truth speed < 0.02 m/s and gyro norm
  < 0.05 rad/s, the bias-corrected accelerometer must point along R_RB^T z within 1.0 deg and have norm 9.81 +- 0.1.
- Result: 1.59 deg and 9.904 m/s^2, from 3 samples.
- Cause, found by a test (`validate.py`, the DIAG line): the vehicle is not moving at the start (ground-truth speed
  about 0.002 m/s) but vibrates; per-sample gyro norms sit between 0.05 and 0.1 rad/s, so the gyro threshold kept
  only 3 samples, and single samples swing by about 0.25 m/s^2 in norm. A comparison of the predicted specific force
  R_RB^T (a_R + g z) with the accelerometer in 0.5 s blocks over the whole sequence gives a median angle of 0.54 deg
  (95th percentile 1.08 deg, 224 blocks), and the median moves by less than 0.02 deg for time shifts of +-20 ms.
  The quaternion convention is therefore not the cause; the stillness window was mis-specified by me.
- Not done: the window was not changed to make K4 pass.
- Open: the owner may waive K4 and accept the whole-sequence comparison as its replacement, or ask for a new
  pre-registered criterion. Until then chapter 01 shows its open check to the reader.
- Cost: about 15 minutes. Detectable before the run: yes, by plotting the gyro norm of the first second.

## 2026-12-17 chapter 00, C2 drift check: smoke FAIL, closed

- Criterion: RMS position error after k frames within +-10 % of sqrt(3k) sigma_t, sized for 200 Monte Carlo runs.
- Smoke result: ratio 1.155 with 20 runs.
- Cause, found by a test: 4,000 runs over the same 200 frames give 1.0086, so the model and the code are right; the
  RMS of 20 runs has a 9.1 % relative standard deviation, which the +-10 % bound cannot hold. My smoke mode cut the
  number of runs, which is part of the criterion's own statistic, not only the amount of data.
- Change: smoke mode keeps 200 runs and cuts frames only. The bound was not moved. Smoke then passed (1.042), and the
  full run passed (0.958).
- Cost: about 10 minutes. Detectable before the run: yes, from the stated sample size.

<!-- chapter ledgers: generated by tools/integrate.py -->
## Entries kept with each chapter

### Chapter 03 (lie-groups)

# Chapter 03 ledger

## G3 GTSAM agrees after the tangent swap (smoke, 2026-12-17)

What failed: Rot3 Logmap, Pose3 Logmap and Pose3 LogmapDerivative differed from slamkit by up to 2e-4 against a
1e-9 bound. Expmap, ExpmapDerivative and AdjointMap agreed to 3e-12 or better.

Test that found the cause: rotations built by scipy from a known rotation vector at pi - d. For d = 0.03, GTSAM's
Rot3.Logmap misses the known vector by 5.2e-4 rad; slamkit.lie.log_so3 and scipy both recover it to 1e-15. Split by
angle, over 300 random poses each: below pi - 0.04 every GTSAM log agrees with slamkit to 9e-12; within 0.04 of pi
the differences reach 1.7e-3. The disagreement is GTSAM 4.2's near-pi branch of the rotation log (it switches when
trace + 1 < 1e-3, that is within about 0.032 rad of pi), and slamkit is the one that matches the known answer.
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

### Chapter 04 (probability)

# Ledger, chapter 04

## 2026-12-17 F1 (EKF linearised far from the truth turns overconfident): FAIL in the smoke run, open

- Criterion, written before the first run: tuning B started 120 deg from the truth with sigma0 = 120 deg; the first
  NEES below 9.35, and within 5 s a NEES above 100 while the smallest attitude sigma is below 12 deg.
- Result (smoke, first 30 s of V2_01): first recorded NEES 5.98, the largest in 5 s; smallest sigma then 29 deg.
  The filter did not become overconfident.
- Test that found the cause (a trace of error, sigma and NEES over the first 1000 updates, at two values of sigma_f):
  with tuning B's sigma_f = 5.2 m/s^2 the first update shrinks the tilt sigma only from 120 to 28 deg, and the error
  falls 120, 72, 45, 32, 17, 10 deg over the first 10 updates at the same pace as sigma, so NEES stays between 0.5 and
  6. With sigma_f = 0.5 m/s^2 the first update collapses sigma to 3 deg while the error is still 69 deg; NEES stays near
  400 to 500 and the error stalls at 22 deg for 5 s. The failure the check was written for needs an update that is
  very informative compared with the prior at a bad linearisation point; tuning B's measurement is too weak for that.
  My criterion paired the bad start with the wrong tuning.
- Also: `run_attitude` records each sample after its update, so "first NEES" is after one update, not the
  NEES of the starting state (which is 1.0 by construction). The check was not changed.
- What changed: nothing in F1. Post hoc checks PF1 and PF2 (labelled so in results.json) repeat F1 and F2 with
  sigma_f = 0.5 m/s^2 and the same thresholds.
- Open: F1 stays failed as written. The owner may waive it and accept PF1, or ask for a new criterion.
- Cost: about 15 minutes. Detectable before the run: yes, by computing the first update's sigma for tuning B's
  sigma_f by hand (120 deg prior against a 5.2 / 9.81 rad measurement gives about 28 deg).

### Chapter 05 (batch-estimation)

# Ledger, chapter 05

The first smoke run (2026-12-17, 6.5 min, first 2500 KITTI 00 frames) failed D1, G1, G2, V3, R1, R2 and R3, and raised
`RuntimeWarning: divide by zero encountered in log` at the R3 slope fit. Work stopped until a test found each cause.
The tests are in the scratch folder `ch05-tests` (t_gtsam.py, t_robust.py, t_more.py, t_mu0.py, t_huber.py, t_r2.py,
t_r2b.py); their findings are copied here.

## 2026-12-17 Bug in slamkit.opt: LM's starting damping was scaled twice (D1, R3, the log warning), open

- Symptom: on Gao's curve LM took 27 iterations where GN took 12; in R3 the Geman-McClure solve rejected its first
  step and stopped by the step-size test with a zero shift (mu ended at 3.6e4 and 1.1e3), so log(0) in the slope fit.
- Test (t_mu0.py): Madsen et al. 2004, eq. 3.14 (pdf p. 14) sets mu_0 = tau max a_ii for the damping D = I. I used
  that with D = diag(H), so the scale entered twice. With mu_0 = tau for D = diag(H) the curve fit takes 11 iterations
  and 17 factorisations instead of 27 and 32 (Nielsen), and Geman-McClure converges in R3 (shift 1.6e-4 m at m = 5,
  8.9e-8 m at m = 50).
- Fix: `mu = tau if scaling == "marquardt" else tau * max diag(H)`. Checks unchanged.
- D1 (Nielsen converges from at least as many starts and needs no more iterations than x10) failed with 1491 starts
  each and median 18 against 13 iterations. The mu_0 bug is the suspected cause (Nielsen lowers mu by at most 3x per
  step, so an over-large mu_0 costs it more); the rerun decides it.
- Cost: about 40 minutes. Detectable before the run: yes, by reading eq. 3.14 against my own D.

## 2026-12-17 D1: Nielsen's update needs more iterations than x10 on the curve surface, open

- Criterion, written before the first run: Nielsen converges from at least as many of the 1681 starts as Marquardt's
  x10 rule, and its median iteration count over the starts where both converge is not larger.
- Result (second smoke run, after the mu_0 fix): both converge from all 1681 starts; median 15 against 12 iterations.
  The mu_0 bug was not the cause.
- Test (t_d1.py, t_d1b.py): rejected steps are the same (median 5 for both). Splitting each run at the first iterate
  within 1e-3 of the minimiser: the end game is 4 iterations for both; the approach is 12 iterations for Nielsen and
  8 for x10, and mu on arrival is 1.5e-5 against 1.0e-7. Gauss-Newton steps along the LM path are mostly good on this
  surface, so the rule that divides mu by 10 per success reaches undamped steps sooner than Nielsen's, which divides
  by at most 3.
- My criterion was wrong, not the code: Madsen et al. (pdf p. 8) compare Nielsen's rule with Marquardt's eq. 2.20
  (x2 / divide by 3 at 0.25 and 0.75), not with x10. D1 stays failed as written; validate.py now also prints the split
  (values d_open_*, d_end_*, d_mu_*) so the chapter can show it.
- Cost: 20 minutes. Detectable before the run: yes, by reading which rule the source compared against.

## 2026-12-17 Bug in the V3 harness: a zeroed eigenvector, open

- Symptom: V3 cross-range variance ratio 0.000.
- Test: `U * np.sign(U[1])` turns U = I into [[0, 0], [0, 1]]: the bearing problem's covariance is diagonal, so
  U[1, 0] = 0 exactly and its sign is 0.
- Fix: multiply by `np.where(U[1] < 0, -1, 1)`. The check is unchanged.
- Cost: 10 minutes. Detectable before the run: yes, by printing U once.

## 2026-12-17 G1, G2: GTSAM 4.2's BetweenFactorPose3 drops Jr^-1(r), open

- Results: positions 5.7e-5 m apart (criterion 1e-6), costs 11.961113927 (slamkit) and 11.961114224 (GTSAM);
  marginals 7.7e-5 apart (criterion 1e-6).
- Test (t_gtsam.py, now `test_exact_false_equals_gtsam_between_jacobian`): GTSAM's linearised factor equals (-Ad, I)
  to machine precision, while the exact Jacobian is (-Jr^-1(r) Ad, Jr^-1(r)); the two differ by 0.15 for a residual of
  0.3 m and 0.2 rad. t_r2.py: GTSAM's Marginals equal the inverse of slamkit's Hessian built with GTSAM's Jacobian
  to 9.5e-12. t_r2b.py: GTSAM's LM stops after 4 iterations with lambda at its bound, where the exact gradient is
  1.7e-2; slamkit's exact LM from there moves 5.7e-5 m and lowers the cost to its own value.
- What changed: `PoseGraph(..., exact=False)` reproduces GTSAM's Jacobian. Post hoc checks G1b and G2b test the
  explanation. G1 and G2 stay failed as written: my criteria assumed GTSAM uses the exact Jacobian.
- Cost: about 45 minutes. Detectable before the run: yes, by linearising one GTSAM factor with a large residual.

## 2026-12-17 R1: Geman-McClure from dead reckoning lands in a wrong minimum, open

- Result: ATE L2 40.55 m, Huber 8.42 m, Cauchy 4.136 m, Geman-McClure 10.51 m; clean L2 4.134 m. The criterion
  needed Cauchy and Geman-McClure within 1.2x the clean ATE.
- Test (t_robust.py): at dead reckoning the two true loop closures have u = 104 and 75 and the false one u = 913.
  Geman-McClure's weight at u = 104 is 1e-6, so it rejects the true closures too; from dead reckoning it reaches cost
  18.866 (ATE 10.51 m), from the clean L2 solution cost 18.062 (ATE 4.11 m). A redescending kernel needs a start
  inside its basin (Barfoot, pdf p. 211, points to graduated non-convexity for this).
- Huber's 8.42 m is the same from both starts (cost 2888.605): it is Huber's minimum, bounded but non-zero influence.
- What changed: nothing in R1. It stays failed as written; the text shows it.
- Cost: 20 minutes. Detectable before the run: yes, by computing u of the true closures at the start.

## 2026-12-17 R2: GTSAM's robust solves stall where the exact gradient is not zero, open

- Result: GTSAM against slamkit, Huber 6.7 m, Cauchy 1.9e-2 m, Geman-McClure 3.2e-3 m (criterion 1e-5 m).
- Test (t_r2.py): with Jr^-1 replaced by I in slamkit, Cauchy matches GTSAM to 2.3e-10 m and Geman-McClure to
  4.2e-6 m. Huber stays 4.8 m apart, so t_r2b.py: at GTSAM's Huber answer the exact gradient is 6.1e2 and the cost
  2917.35; slamkit's exact LM from there reaches cost 2888.61, the same as from dead reckoning. GTSAM's approximate
  direction stops being a descent direction near the false closure's large residual (u = 913, Jr^-1 far from I).
  Raising GTSAM's lambda bound from 1e5 to 1e12 does not change it (t_more.py).
- What changed: post hoc check R2b (slamkit from GTSAM's answer reaches slamkit's answer). R2 stays failed.
- Cost: 30 minutes. Detectable before the run: partly, by the G1 factor test above.

## 2026-12-17 R3: Huber's IRLS was still moving at the 300-iteration cap, open

- Result: slopes L2 +1.01, Huber +0.19 (criterion 0 +- 0.15), Cauchy -1.02, Geman-McClure nan (the mu_0 bug above).
- Test (t_huber.py, m = 5 m, after the mu_0 fix): every step is accepted, the false closure's u falls 43.2, 42.0,
  41.5, 41.3 per 100 iterations and the largest position step per 100 iterations falls 0.64, 0.15, 0.060, 0.023,
  0.008 m: linear convergence with a ratio of about 0.99 per iteration, so 300 iterations leave the shift about 0.1 m
  short. The loop pair is 205 keyframes apart, so the rest of the graph holds it weakly against the outlier's
  stiffness k/u.
- What changed: the R3 solves get 5000 iterations and report whether every one converged; the criterion and its bands
  are unchanged. This is a harness change made after a failure, so the owner may reject it; R3's first result stays
  here.
- Cost: 25 minutes. Detectable before the run: yes, by checking the converged flag the solver already returned.
- Third smoke run (cap 5000, mu floor fixed): every solve converged; slopes L2 +1.01, Huber +0.24, Cauchy -1.02,
  Geman-McClure -3.19. Huber still fails, so the cap was not the cause.
- Test (t_r3.py): one weighted Gauss-Newton step from the clean solution, which is the linear response to the
  outlier's pull, gives shifts 0.348, 0.360, 0.366, 0.370 m (slope +0.026), with the exact Jacobian and with Jr^-1 := I
  alike; the full solve gives 0.88, 1.16, 1.38, 1.53 m. t_r3b.py (Huber threshold k/10 on every block) was
  confounded, because it changes the clean graph too. t_r3c.py: Huber on the outlier block only and least squares on
  every other block gives 0.3723 m at all four offsets (slope -0.000); in the all-Huber solve one true block ends with
  u > k, at m = 5 and at m = 50, against none in the clean solve.
- Cause: the outlier copies the true loop closure between the same keyframes (39 and 244), so the tug-of-war pushes
  the true closure itself past k; Huber then down-weights it too, by k/u, which falls as the offset grows, and the
  graph gives way further. The influence prediction holds for the outlier's own pull; my criterion ignored the kernel
  on the other blocks. Cauchy and Geman-McClure move the graph by millimetres or less, so their true closure stays
  below k and their slopes match.
- Full run (455 keyframes, six loop closures): R3 passes, Huber slope +0.01, every solve converged. The failure was
  in the smoke graph only; the entry stays for the record.
- Cost: further 40 minutes. Detectable before the run: partly, by asking which other blocks a 1 m shift pushes past k.

## 2026-12-17 Warning in the second smoke run: LM's damping underflowed to zero, open

- Symptom: `RuntimeWarning: invalid value encountered in scalar multiply` at `mu, nu = mu * nu, 2 * nu` in
  slamkit/opt.py, during R3 (whose solves now get 5000 iterations).
- Test (t_warn.py, R3 Huber at m = 5 m on the smoke graph, warnings raised as errors): every step is accepted, so
  Nielsen's rule divides mu by 3 each time; mu is exactly 0 from iteration 671, a later rejected step multiplies 0 by
  nu until nu overflows to inf, and 0 * inf = nan. The solve stopped after 1002 iterations, not converged.
- Fix: mu is floored at 1e-20 mu_0 after every accepted step. No check changed. The warning test is rerun on the
  fixed code, and the smoke run again.
- Cost: 15 minutes. Detectable before the run: yes; the R3 trace in t_huber.py already showed mu at 1.9e-51.

## 2026-12-17 G1b (post hoc) fails in the full run by slamkit's own stopping accuracy, open

- Criterion (post hoc, written before it was run): exact gradient at GTSAM's answer above 1e-6, GTSAM's cost above
  slamkit's, and slamkit LM started from GTSAM's answer within 1e-6 m of slamkit's answer.
- Result (full run, 455 keyframes): gradient 2.1e-2 and costs 28.511033651 (GTSAM) against 28.511031595 hold;
  the end points are 1.3e-6 m apart. Smoke: 5.6e-8 m, pass.
- Test (t_g1b.py, t_g1b2.py): slamkit LM from dead reckoning stops after 13 iterations with an exact gradient of
  3.4e-6; from GTSAM's answer it stops with 8.1e-10. Three Gauss-Newton steps from each bring both to 6e-10 and to
  7.4e-13 m of each other, moving the first by 1.4e-6 m. The step LM could not take predicts a cost decrease of
  9.8e-14 on a cost of 28.5, a few units of rounding: the gain-ratio test cannot tell it from zero, rejects it, raises
  mu and stops. My 1e-6 m threshold was finer than an LM run on this cost can resolve.
- What changed: nothing. G1b stays failed as written; the explanation of G1 (GTSAM stops where the exact gradient is
  2.1e-2) is not affected.
- Cost: 15 minutes. Detectable before the run: yes, by comparing the predicted decrease of the last step with the
  rounding of the cost.

### Chapter 06 (slam-2d)

# Ledger, chapter 06

The first smoke run (2026-12-17, 35 s, levels 0.1, 0.4, 1.6 deg per step, spacings 2.0, 0.7, 0.35 m, every Monte
Carlo at its full count) failed J1b, E1b, E1d, G1, Q1a, A1a, A1b, A1c and X1. No warnings. Work stopped until a test
found each cause. The tests are in the scratch folder `ch06-tests` (t_a1.py, t_a1b.py, t_rest.py, t_more.py, t_x2.py);
their findings are copied here. Every check stays as written; the post hoc checks named below were written before
they were run, and those that test a pattern seen in the smoke use fresh seeds.

## 2026-12-17 J1b: Julier and Uhlmann's "less than 6 %" is one run, not the median, open

- Criterion: median over 50 runs of the final heading variance over the initial, after 2000 updates, below 0.06
  (their printed value, pdf p. 5).
- Result: median 0.223.
- Test (t_rest.py): the spread over the 50 runs is wide: minimum 0.008, 10th percentile 0.097, median 0.223, 90th
  percentile 0.299; 5 of the 50 runs end below 0.06. After 20000 updates the median is 0.152, so the variance keeps
  falling. Their figure shows one realisation, which my criterion compared with a median. The ideal EKF (J1a) keeps
  the variance to machine precision, as their theorem says, and the EKF's heading NEES is 22.5 against a band to 1.43
  (J1c), so the spurious information is reproduced; its size in one run is not a property of the method.
- Cost: 10 minutes. Detectable before the run: yes, by asking what a single run's number is evidence of.

## 2026-12-17 E1b: in this world the EKF is back inside the band by the last pose, open

- Criterion: EKF mean final-pose NEES above the band [2.36, 3.72] at 1.6 deg per step.
- Result: 3.32 (smoke); 3.12 (full run).
- Test (t_more.py): the EKF's mean NEES over the run peaks just after the loop closes, 9.98 at pose 169, and is 6.97
  at pose 170, 5.18 at 180 and 2.70 at 190. The EKF's own heading sigma never exceeds 3.0 deg (median at the end
  1.2 deg, batch 1.2 deg): the robot sees landmarks at every pose, so the 22 deg that odometry alone would accumulate
  never builds up. A quarter lap of re-observation after the closure repairs what the closure did. The final pose,
  which I chose before knowing the curve, is the wrong time to look.
- Post hoc E1e, on 50 fresh runs: NEES at pose k_c + 2.
- Cost: 15 minutes. Detectable before the run: partly, by computing the heading sigma the landmarks allow.

## 2026-12-17 E1d and G1: one run of LM from dead reckoning ends in a wrong minimum, open

- Criteria: E1d batch NEES inside the band at every level; G1 LM from dead reckoning and from the truth reach the same
  cost in at least 49 of 50 runs, gradient below 1e-6.
- Result: at 1.6 deg the batch mean NEES is 53.5 (smoke) and 56.6 (full run); G1 49/50 at 1.6 deg, gradients up to
  7.5e-5 (smoke) and 6.6e-5 (full run).
- Test (t_rest.py): run 27 at 1.6 deg dominates the mean: its dead reckoning ends 55 deg off, LM from there stops at
  cost 7749 with the last pose 4.2 m and 52 deg off, while LM from the truth and from the EKF's estimate both reach cost
  686. Without that run the mean NEES is 3.0. For the gradient (t_more.py): 7 of 100 runs at 0.1 and 0.4 deg stop with
  a largest gradient entry above 1e-6 (worst 8.9e-6, with mu at 6e5); ten more Gauss-Newton steps take it to 5e-11
  and change the cost by 0, below its rounding (1.5e-13 on 673). The 1e-6 gradient part of G1 is tighter than the
  stopping accuracy of opt.solve, as in chapter 05's G1b.
- Post hoc G1b and E1f: LM from the EKF's estimate.
- Cost: 20 minutes. Detectable before the run: the wrong minimum yes, from the 22 deg of accumulated heading noise;
  the tolerance yes, from chapter 05's ledger.

## 2026-12-17 Q1a: memory hierarchy and machine load, not the algorithm, open

- Criterion: log-log slope of ekf_update time over the three largest sizes in [1.7, 2.3].
- Result: first smoke (n = 100, 200, 400) 2.54; an earlier full run (n = 400, 800, 1600) 1.98; the full run whose
  numbers the chapter shows 2.30, above 2.3 before rounding (load average about 25 on 32 cores from other jobs).
- Test 1 (t_more.py, smoke): timing P - K S K^T alone, the time per entry is 1.5 ns at n = 100 and 4.1 to 5.9 ns from
  n = 200 on (P is 1.3 MB at n = 200, past the L2 cache per core).
- Test 2 (t_q1.py, t_q1b.py, under the same load as the full run): ten repeats of the full run's timing give slopes
  2.60 to 2.92; per entry, ekf_update costs 3.7 ns at n = 400 and 6.3 ns at n = 1600, and a plain P.copy() costs
  0.23 to 0.26 ns from n = 200 to 800 and 1.49 ns at 1600, where P (82 MB) exceeds the 36 MB L3 cache. The update is
  memory bound, the largest size crosses the last-level cache, and on a shared machine the cost of that crossing
  depends on the other jobs. The check cannot isolate the O(n^2) growth on this machine; it is unchanged.
- Cost: 25 minutes. Detectable before the run: yes, by comparing the matrix sizes with the cache sizes.

## 2026-12-17 A1a and A1c: at 2 m the errors are first sightings, not swaps, open

- Criteria: NN's wrong-scan rate at 0.35 m exceeds its rate at 2.0 m by 0.2; both rates at most 0.05 at 2.0 m.
- Result: NN 0.515 at 2.0 m and 0.495 at 0.35 m; JCBB 0.115 at 2.0 m.
- Test (t_a1.py, 40 runs): at 2.0 m, 15 of the 16 wrong pairings are a landmark measured for the first time at the
  loop-closure pose and paired with its twin, already in the map; the right answer was "new". The twins of a site 2 m
  apart enter the 6 m range at different poses. At 0.35 m all 20 are swaps between twins. No other site's landmark is
  within 1.5 m of any landmark at either spacing. My criterion assumed every error would be a swap between two mapped
  landmarks; a gate cannot tell a new landmark from a mapped one inside it.
- Cost: 15 minutes. Detectable before the run: yes, by listing what a measurement inside the gate can be.

## 2026-12-17 A1b: one old site in view at the loop closure, open

- Criterion: where NN errs in at least 20 % of scans, JCBB errs in at most half as many.
- Result: 0.7 m NN 0.275, JCBB 0.280; 0.35 m NN 0.495, JCBB 0.380.
- Test (t_a1b.py, 200 trials each): the loop-closure pose measures exactly one old site in all 200 trials at 0.7 and
  0.35 m. The other measurements at that pose are of recently mapped landmarks, whose prediction errors move with the
  robot, so they carry no information about the loop's error; with one old site, joint compatibility has nothing to
  check one pairing against. Robot sigma there: 1.9 deg, 0.80 m.
- Post hoc A2: the loop first closed at the first pose with two old sites in view (old measurements in between
  withheld). Smoke: NN 0.740 and JCBB 0.045 at 0.7 m; 0.905 and 0.060 at 0.35 m.
- Cost: 15 minutes. Detectable before the run: yes, by counting the old sites in view at k_c.

## 2026-12-17 X1: the EKF recovers from one wrong pairing when the rest are right, open

- Criterion: one wrong pairing at the loop closure, everything else known: median fraction of landmarks outside
  their 99 % ellipse at least 0.25, and 0.2 above the clean runs.
- Result: median 0.00 for both (17 of 50 corrupted runs have some landmark outside).
- Test (t_more.py): the wrong update moves the robot by 1.09 m (median; its sigma before was 0.50 m), but the final
  pose differs from the clean run's by 0.039 m and the largest landmark difference is 0.099 m: the next quarter lap of
  correct measurements pulls the map back. 80 % of the injected pairings pass the individual gate, so nearest
  neighbour could have made them. The folklore that one wrong association ruins an EKF map holds when the error
  feeds later associations, not here.
- Post hoc X2: association in the loop.
- Cost: 10 minutes. Detectable before the run: no.

## 2026-12-17 X2 (post hoc, smoke): association in the loop duplicates the map, open

- Criterion, written before it ran: with NN in the loop at d = 0.7 m, median fraction of map slots outside the 99 %
  ellipse of their creating landmark at least 0.25 and 0.2 above known association.
- Result (smoke): known 0.00, NN 0.14, JCBB 0.14.
- Test (t_x2.py, 30 runs): both NN and JCBB in the loop make about 20 wrong pairings per run (median 20 and 19) and
  leave 74 and 75 map slots for 60 landmarks: 14 duplicates, created when a mapped landmark failed the gate. NN's
  first wrong pairing is at pose 74 (median), JCBB's at 155; JCBB never pairs a first sighting with a mapped
  landmark, NN does 6 times per run. The final position error is 0.29 m (NN) and 0.23 m (JCBB), at most 1.9 m. The
  map is damaged by duplicates and wrong merges, but most slots stay near the landmark that created them, which is
  what my metric measured.
- Cost: 15 minutes. Detectable before the run: partly.

## 2026-12-17 Full run

The full run (99 s, no warnings) failed J1b, E1b, E1d, G1, Q1a, A1a, A1b, A1c, X1 and X2, and passed T1, J1a, J1c,
E1a, E1c, E2, C1a to C1c, Q1b, Q1c, F1a, F1b and the post hoc E1e, G1b, E1f and A2. Q1a passed in an earlier full run
(1.98) and failed in this one (2.30, entry above). In the full run, E1b's NEES peaks at 11.5 at pose 169; E1d's wrong
minimum is a run whose dead reckoning ends 18 deg off (pose NEES 2707, the other runs 2.52), while another run with
74 deg of dead-reckoning heading error converges, so the heading error alone does not predict it. X2: 19 (NN) and 18
(JCBB) wrong pairings per run, 76 map slots for 60 landmarks with either. exercise.py --reference: all agree.

### Chapter 07 (cameras)

# Chapter 07 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-17 self-found error: slamkit's covariance reported 0 px for an unobservable focal length (fixed)

- Seen in the smoke values: on the 15 parallel views, slamkit's standard deviation of fx was 0 px (OpenCV's 0.010 px)
  while fx had drifted from 458.65 to 550.4 px with an RMS as good as the truth's. No check failed; C5 tests the
  singular values, not this number.
- Test that found the cause: on a second set of parallel views the unscaled J^T J has a condition number of 4.3e16,
  past double precision; pinv(J^T J, rcond=1e-15) then drops the near-null direction and gives 0.018 px. The same J
  with unit-norm columns before inverting gives 8061 px, and its scaled singular-value ratio is 4e-7.
- Fix: slamkit.camera.covariance scales the columns before the pseudo-inverse; calibrate, C4 and the tilt sweep use
  it; tests/test_camera.py guards it. OpenCV's reported 0.010 px is the same symptom; its source was not read.
- Cost: 15 minutes. Detectable before the run: yes, by testing the covariance on the degenerate case it is meant
  to expose.

## 2026-12-17 Z2 (post hoc): FAIL, open

- Check (written after Z1 failed, labelled post hoc): Zhang's simulation with every t_z divided by 10 gives mean
  relative errors below 0.3 % in alpha and beta and below 2 px in u0 and v0.
- Result (smoke): alpha 0.333 %, beta 0.342 %, u0 1.57 px, v0 0.84 px; no closed-form failures.
- Test that found the cause: the covariance s^2 (J^T J)^-1 at the truth, for this geometry and 0.5 px noise,
  predicts mean absolute errors of 0.325 %, 0.330 %, 1.49 px and 0.89 px (0.798 sigma). The measured errors match it
  within Monte Carlo noise, and C4 shows slamkit's spread equals its covariance. The estimator is at its noise floor,
  so the "less than 0.3 %" printed by Zhang cannot be reached in this reading of their geometry; their setup is not
  printed completely enough (units of t, exact pattern spacing) to reproduce it to that precision.
- Status: open. Cost: 10 minutes. Detectable before the run: yes, by computing the covariance first.

## 2026-12-17 Z1: FAIL, open

- Check (written before the first run): Zhang's Sect. 5.1 simulation, planes as printed (t in cm, t_z about 500),
  sigma 0.5 px, 100 trials, mean relative error below 0.3 % in alpha and beta, below 2 px in u0 and v0.
- Result (smoke): alpha 23.6 %, beta 25.6 %, u0 158 px, v0 98 px; the closed form failed in 6 of 100 trials.
- Tests that found the cause: (1) the printed geometry puts the 18 x 25 cm pattern at 5 m, where it covers 45 x 42 px
  of the 512 x 512 image; (2) OpenCV's calibrateCamera, written independently of slamkit, on the same geometry
  (zero skew) gives errors of 70 % and 57 % in alpha and beta and 43 px in u0; with t_z divided by 10 (pattern about
  450 px wide) it gives 0.28 %, 0.27 %, 1.4 px and 0.96 px, close to Zhang's printed numbers. The printed t cannot
  produce the printed accuracy. Pre-scaling the pixel coordinates was tested first and changed nothing (58 against
  68 closed-form failures in 1000 trials), which ruled out conditioning of V.
- Code change: the first smoke run stopped with an exception when the closed form returned no K. Those trials are now
  counted and left out of the mean (as Zhang does for their Fig. 3); the thresholds were not touched. Noted in the
  validate.py docstring.
- Status: open; the owner may accept Z2's reading of the geometry or ask for another check.
- Cost: about 40 minutes including the solver fix below.

## 2026-12-17 self-found error: the calibration solver did not converge (fixed before any check used it)

- The first slamkit.camera.calibrate used scipy's trf method with a sparse Jacobian pattern. scipy then solves the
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

### Chapter 08 (features)

# Chapter 08 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-17 K2: FAIL, open

- Check (written before the first run): slamkit.klt on KITTI 00 frame 1000 and a copy moved by a Fourier shift of
  (2.3, -1.6) px; error median below 0.02 px and 95th percentile below 0.1 px over 300 corners.
- Result (smoke): median 0.0284 px, 95th percentile 0.0504 px. The median bound fails.
- Tests that found the cause: (1) eps 1e-6 and 300 iterations instead of 0.01 and 30: median 0.0281 px, so the
  tracker has converged and the stopping rule is not the cause; (2) an integer shift (2, -1) is recovered to 4e-8 px,
  so the Gauss-Newton machinery and the pyramid are right; (3) at a half-pixel shift the median error falls to 0.010 px
  and its signed median to 8e-4 px, as a symmetric interpolation error would; (4) the bilinear model of the shifted
  image differs from the band-limited (Fourier) one by 4.7 grey levels RMS, cubic interpolation by 2.4. The tracker
  converges to the minimum of its own cost, and bilinear interpolation moves that minimum by about 0.02 to 0.03 px at
  fractional shifts. K1 shows OpenCV's tracker gives the same answer to 0.002 px, so OpenCV carries the same bias.
  The 0.02 px bound was a guess, not derived from the interpolation error.
- Post hoc check K2b records tests (1) and (2); the value k2_cv_median records OpenCV's error on the same shift.
- Status: open. Cost: 15 minutes. Detectable before the run: yes, by tracking one fractional Fourier shift.

## 2026-12-17 self-found error: the first smoke run deadlocked (fixed before any result)

- validate.py forked its worker pool after OpenCV had started its own thread pool in the parent; the 16 children sat
  at 0 % CPU for ten minutes. Test: process listing (workers idle, parent idle). Fix: the pool uses the "spawn" start
  method. No check was involved and no number was produced by the deadlocked run.

## 2026-12-17 self-found error: a unit test assumed the wrong image (fixed)

- tests/test_features.py first asserted that moving a projected point 3 px across its epipolar line in image 2 gives
  an epipolar_distance of exactly 3 px for at least one point. epipolar_distance returns the larger of the two
  point-to-line distances, and in that forward-motion geometry the image-1 distance was always the larger. The test
  now checks the image-2 distance by an independent formula, the bound e >= 3 px, and symmetry under swapping the
  images. The library was not changed.

## 2026-12-17 self-found error: SIFT repeatability was 83 % on an identical image (fixed, no check involved)

- Found in the first full run: the degradation sweep's level-0 repeatability (image against itself) was 100 % for
  ORB and Shi-Tomasi but 83 % for SIFT on both datasets. A warning, so investigated before use.
- Test: OpenCV's SIFT returns one keypoint per dominant orientation, so 17.4 % (KITTI 1000) and 18.2 % (EuRoC 700) of
  its keypoints share an exact location with another; the mutual-nearest-neighbour pairing keeps only one of each
  group. Removing duplicate locations gives 100 % on both images.
- Fix: repeatability() counts each location once, which is Mikolajczyk et al.'s unit (a region). Earlier SIFT
  repeatability values were low by about a sixth; they were not used in any text. Detectable before the run: yes,
  by scoring an image against itself.

## 2026-12-17 self-found error: an empty match set was scored as a 0 % inlier rate (fixed)

- In the degradation summary a pair with no accepted matches contributed an inlier rate of 0, so Lucas-Kanade at
  gains 0.25 and 4 (where every track is rejected) showed 0 % instead of "no matches". The rate is now the median
  over pairs that have at least one accepted match, and "n/a" when none has; the match count still reports the
  zeros. No check involved.

### Chapter 09 (two-view)

# Chapter 09 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-17 full run 3: C1, C2, T3, T3c and P2 failed (open; the checks stand as written)

- C1 measured 0.124 deg and 0.59 deg over 96 KITTI pairs, 0.324 deg and 1.80 deg over 35 EuRoC pairs (limits
  0.05 deg and 1 deg). Cause as in smoke run 2: OpenCV returns a five-match minimal model (C1b, 178 of 178 pairs),
  the course a refit to all inliers.
- C2 passed every KITTI gap (largest 0.096 deg, 0.93 deg) and EuRoC gap 32 (0.300 deg, 1.59 deg) and failed EuRoC gap
  16 on direction: 3.06 deg against 3 deg (OpenCV 2.00 deg). Test (scratch `c2test.py`, the same 20 pairs): the
  per-pair errors run from 0.60 deg to 69 deg; the eight-point refit to OpenCV's own inliers gives a median of
  3.10 deg, so the difference from OpenCV is the refit, not the consensus set (course 66 %, OpenCV 76 % inliers).
  Frame 2224 (baseline 1 mm, no direction exists) is one of the 20, and the ground truth's own epipolar residual has
  a P90 above 2 px on 7 of the 20 pairs. The median of 20 pairs this spread cannot separate 3.06 deg from 3 deg.
- T3 (ratios 0.89 to 3.20, slope 0.78, 3618 points) and T3c (0.82 to 2.44, slope 0.80, 32 of 60 pairs) failed; the
  stereo version T3b passed (0.77 to 1.32, slope 0.90). Cause as in smoke run 3: KITTI's ground-truth pose error.
- P2 measured 0 deg for OpenCV (it ignores `cv2.setRNGSeed`, smoke run 2); P2b passed at 90 deg.
- Two pairs gave no estimate (KITTI 3268 to 3284, EuRoC 423 to 455), each with 5 inliers in 20000 samples.
- The numbers changed from the smoke runs because of the refit fix of full run 2. Status: open.
- Full runs 4 and 5 (exercise numbers and two exported keys added, no estimator changed) gave the same outcome on
  every check.

## 2026-12-17 full run 2: the eight-point refit lost the consensus on stereo pairs (library fixed; no check changed)

- The second full run stopped in the post hoc T3b code: on the KITTI stereo pairs of frames 1684, 3947 and 4174 the
  course RANSAC's best sample had 316, 660 and 292 inliers and the least-squares refit to them kept 7, 3 and 4.
- Test (frame 3947, the 713 matches whose rows agree within 1 px): the eight-point solution as a rank-2 matrix
  leaves them a median of 0.12 px from their epipolar lines (P90 0.36 px); the same matrix with its two singular
  values set equal (eq-e-project, Gao pdf p. 162; Scaramuzza and Fraundorfer pdf p. 8) leaves them 1.67 px away
  (P90 1.90 px), outside the 1 px threshold. Its singular values were 1 and 0.9955. Hartley normalisation on or off
  changes nothing (21 against 25 inliers). The rectification is not the cause: the row of a match in the left image
  against the right has a slope within 0.1 % of 1 on eight frames, with both signs.
- Fix: `ransac_essential` keeps the refit only when it keeps at least as many inliers as the best sample, otherwise
  it returns the best sample's E. Regression test `test_ransac_never_returns_fewer_inliers_than_its_best_sample`.
  Open question, not tested: why a 0.45 % difference in singular values costs 1.5 px here.

## 2026-12-17 full run 1: crashed on a pair with no consensus (handled; no check changed)

- The first full run stopped in `ransac_essential` ("5 inliers in 20000 samples") on EuRoC 423 to 455. Test: the
  pair turns by 35.7 deg; of its 46 SIFT matches 2 lie within 1 px of the ground-truth epipolar lines (4 within
  2 px). OpenCV's five-point RANSAC returned a model with 15 inliers there; the course RANSAC finds no eight that
  agree. EuRoC 1211 to 1243 (46.2 deg, 79 matches, 2 within 1 px of ground truth) refitted to 2 inliers.
- The same run warned of 0/0 in `epipolar_distance`. Test: on EuRoC 1211 to 1243, warnings raised as errors stop at
  a sample whose eight image-2 points hold six distinct locations (two matches to one keypoint). The eight-point
  solution then places the epipole on the repeated point and that match's epipolar line is zero. The distance is
  NaN and NaN is never an inlier, so no number was affected; the warning is now silenced at that call only, with
  the reason in a comment.
- Change: a pair whose RANSAC ends with fewer than eight inliers is reported as "no estimate" (listed in
  results.json, `failed_list`) and left out of the medians; the checks are unchanged.

## 2026-12-17 smoke run 3: post hoc T3b and T3c failed (causes found by tests)

- T3b (the triangulation test on KITTI stereo pairs) failed in the smoke run with ratios 1.09 and 0.75 but a slope of
  0.07 from two bins. Test: with only three frames, two bins of predicted sigma hold 30 points, and their predicted
  sigmas differ by too little to fit a slope. Binning the same 197 points by quartiles of predicted sigma (0.13 to
  0.78 m, a factor of six) gives ratios 1.18, 1.09, 0.81, 1.18. A smoke-size effect; the full run has seven times
  the points. The check is unchanged.
- T3c (the same on temporal pairs that pass chapter 08's trust test) failed with ratios 1.39 to 3.10 and slope 0.65.
  Test: the per-pair median of triangulated over Velodyne depth is 1.040, 0.983, 0.979 and 0.990 on the four
  trusted pairs, a baseline-length error of 1.0 to 2.3 cm in KITTI's ground truth. Removing it brings the middle
  bins to 1.2 and 1.3 but leaves the nearest bin at 2.6. The trust test bounds the ground truth's error across the
  epipolar lines only; an error along them (the length of t, part of the rotation) moves every triangulated depth
  and is invisible to it. On the stereo pairs, triangulated with the same code and scored against the same
  Velodyne, the formula holds, so neither the Velodyne association nor the formula is the cause.
- Status: open if the full run fails them.

## 2026-12-17 smoke run 2: C1, C2, P2 and T3 failed (causes found by tests; the checks stand as written)

Smoke run on 3 reference frames per dataset. Work stopped until each failure had a cause found by a test; the
scratch scripts are in the session scratch folder and the tests that matter are now post hoc checks in `validate.py`.

- P2 (OpenCV's translation direction over 20 RANSAC seeds, median angle > 20 deg) measured 0 deg. Test: on KITTI
  2250 to 2252, `findEssentialMat` returned bit-identical E for three values of `cv2.setRNGSeed`, and a different E
  (max entry change 0.045) when the matches were permuted. OpenCV's RANSAC sampler does not take the global seed, so
  the check measured nothing. The course RANSAC on the same pair gave 76 deg. Post hoc P2b varies OpenCV's samples by
  permuting the matches.
- C1 (course eight-point RANSAC against OpenCV five-point RANSAC, medians within 0.05 deg and 1 deg) measured
  0.155 deg and 1.71 deg on KITTI, 0.99 deg and 7.75 deg on EuRoC. Two causes, each found by a test.
  (1) OpenCV returns the E of its best minimal sample without refitting it to the inliers: on KITTI 2250 to 2252
  exactly seven matches have Sampson residuals below 1e-13 px (five sample matches and two duplicate SIFT locations;
  the next is 4.6e-4 px). The course refits the eight-point solution to all inliers, so the two estimates differ by
  roughly the error of a five-match solution. Post hoc C1b counts these exact matches on every pair.
  (2) On EuRoC 1154 to 1186 (rotation 12.8 deg, baseline 0.18 m) the course RANSAC kept 30 inliers where OpenCV kept
  140 and the ground truth has 111 matches within 1 px. Eight-match samples of noisy wide-angle matches rarely give a
  hypothesis that 1 px of the max point-to-line distance accepts; OpenCV's threshold is on the Sampson distance,
  about sqrt(2) looser for the same matches. The threshold of C1 assumed both would land on the same least-squares
  answer; that assumption was wrong.
- C2 (errors against ground truth) failed on KITTI gap 8 rotation (0.236 deg, OpenCV 0.262 deg) and EuRoC gaps 16
  and 32. Tests: (1) the ground truth's own epipolar residual (chapter 08's statistic) on the course inliers at
  KITTI gap 8 is 1.8, 5.2 and 6.1 px at P90 for the three pairs, 0.15 to 0.5 deg of rotation at f = 719 px, so the
  reference error is larger than the threshold; (2) one of the three EuRoC reference frames (2224) is the MAV at
  rest (baseline 1 mm, rotation 0.0 deg over 32 frames), where no translation direction exists; (3) the EuRoC 1154
  pair is cause (2) of C1.
- T3 (triangulated depth spread against the Velodyne, ratio to eq-tri-sigma in [0.67, 1.5]) measured ratios 1.9 to
  8.5 and slope 0.57. Test: the same code on the stereo pair of each frame (pose from the calibration, not from
  KITTI's ground truth) gave robust spreads of 1.24, 0.72 and 1.75 times the prediction, while the temporal pairs
  ranged from 1.05 (frame 4400, ground-truth residual P90 0.4 to 1.0 px) to 11 (frame 2250, P90 1.3 to 3.2 px, with
  a median error of -8 to -13 predicted sigmas). The formula holds where the pose is right; an error in KITTI's
  ground-truth pose enters as a bias per pair that the formula does not contain. Post hoc T3b (stereo) and T3c
  (temporal pairs that pass chapter 08's trust test) record this.
- Status: open (C1, C2, P2, T3 stay failed if the full run fails them). Cost: about 40 minutes. Detectable before
  the run: P2 by calling findEssentialMat twice with two seeds; T3 by the stereo run; C1 by reading OpenCV's
  RANSAC output against its own sample.

## 2026-12-17 smoke run 1: the lab crashed in RANSAC (fixed before any result)

- What failed: the first smoke run stopped with "SVD did not converge" in the final refit of
  `twoview.ransac_essential`, on KITTI 100 to 116, KITTI 4400 to 4408 and EuRoC 1154 to 1186.
- Test that found the cause: tracing the RANSAC loop on KITTI 100 to 116 (132 matches). The second sample had one
  inlier, so the adaptive sample count was computed for w = 1/132 and s = 8. Then w^s = 1.1e-17, `1 - w^s` rounds to
  exactly 1.0, `log` returns 0 and the count became minus infinity. The loop stopped after two samples and refitted
  E to a single match.
- Fix: `np.log1p(-w^s)` in `ransac_iterations`, a guard that refuses a refit on fewer than eight inliers, and the
  regression test `test_ransac_iterations_tiny_inlier_ratio`. No check was involved and no number came from the
  crashed run. Cost: 10 minutes. Detectable before the run: yes, by evaluating the formula at a small inlier ratio.

## 2026-12-17 self-found error: the midpoint triangulation lost 5e-10 of the depth (fixed)

- `tests/test_twoview.py` asked the midpoint method for points exact to 1e-9 m and got 1.05e-8 m on points 14 to
  30 m away. Test: the same rays solved by `numpy.linalg.lstsq` gave 1.2e-13 relative, the 2 x 2 normal equations
  5.2e-10. Nearly parallel rays make that system ill conditioned, and forming the normal equations squares its
  condition number. The function now solves the 3 x 2 least-squares problem by QR. The library had not yet been used.

### Chapter 10 (visual-odometry)

# Chapter 10 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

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
  rad/m. slamkit against the in-memory means: 4.9e-5; a single-precision copy of the devkit's formula against
  slamkit: 1.2e-5. Cause: the output format, not slamkit.
- Added V3b (post hoc): slamkit against the devkit's in-memory means, 1e-4. V3 unchanged. Full run 3 repeated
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
- Penalty entry (own error): the smoke subset's held-out stretch was never checked for answerability before the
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
- Fix in `slamkit/vo.py::two_view_init`: count points in front with reprojection error below 2 px and return no pose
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

### Chapter 11 (direct-methods)

# Chapter 11 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-17 full runs 1 to 3: L2, L3, X2 and X2b failed, as in the smoke runs (open)

- The full runs (300 frames for the odometry; every pair-based statistic is the same as in the smoke) fail the
  same four checks with the same numbers. The causes are the ones found by the tests below: L2, ECC's default
  5 x 5 Gaussian prefilter (smoke run 3, post hoc L2b passes); L3, fine texture that cubic resampling does not
  reproduce (smoke run 2, post hoc L3b passes); X2 and X2b, one low-contrast pair of 20 whose coarse levels settle
  in a wrong minimum, with no single starting level that works for every pair (smoke runs 2 and 3). No check or
  threshold was changed. Between full runs 2 and 3 only an exercise value was added (`ex_upd`, below).
- Self-found error in the reader's lab: `exercise.py --reference` agreed, but so did a wrong `ic_update` that
  composes with W(-dp) instead of W(dp)^-1, because both converge to the same warp. Test: that variant run through
  the harness printed "all agree". Fix: one composition from fixed (p, dp) is now compared (`ex_upd`, 4.84 px
  against 5.08 px for the wrong form); the wrong form now fails. No check is affected.

## 2026-12-17 full run 1: semi-direct odometry diverged; cut from the chapter (self-found; cause not found; open)

- The semi-direct odometry (`direct.semidirect_vo`, SVO's three steps with stereo depth) ran on KITTI 00 frames
  1000 to 1299 with a median one-frame RPE of 601 mm and 180 deg, and 281 keyframes in 300 frames. No check had been
  pre-registered on it; only its numbers were to be reported. Nothing of it reached the text.
- Per-frame trace (scratch `ch11/diag_semi6.py`): steps 1 and 3 agree with ground truth to 2 to 20 mm per frame up
  to frame 1033; from 1034 the step-3 error grows (36, 80, 159, 353 mm) and feeds the next step 1 through its
  start pose and reference pixels. The ground-truth motion has nothing unusual there (0.92 m and below 0.5 deg per
  frame).
- Tests that did not find the cause: (1) Shi-Tomasi corners instead of gradient-maximum pixels (`diag_semi5.py`):
  still diverges. (2) SVO's affine warp of the keyframe patch (Forster et al. 2014 p. 4 eq. 13; 2017 p. 4), which
  the first version had left out (own error), written as `patch_align` with a known-answer test (a scaled synthetic
  image, found to 0.05 px): still diverges. (3) With the ground-truth pose, Lucas-Kanade moves corners 1.0 px
  (median) from their projections at a one-frame gap, with a common offset of (0.4, -0.7) px and no depth-scale
  term (`diag_step2b.py`), so KITTI's per-step ground truth cannot serve as a sub-pixel known answer for step 2.
  (4) Variants without step 3, and with step 1 against the keyframe (`diag_semi8.py`), also diverged, but that
  script's two error columns came out identical, so the script itself is suspect and its result is not used.
- Decision: cut the semi-direct odometry, `patch_align` and `affine_warps` from `slamkit.direct`, the run from
  `validate.py`, and the trajectory from the figure. SVO is explained in the text without a measurement of it. About
  1.5 h, no commits. The cause is open.

## 2026-12-17 smoke run 3: L2, X2 and post hoc X2b failed (causes found by tests; all three open)

- L3 failed as in run 2, and post hoc L3b passed: 0.027, 0.038, 0.066 at 0.25, 0.5 and 1 px, 0.242 at 4 px, so on
  blurred templates the step difference falls toward zero with the distance from the solution, as the derivation
  says. L4 passed with the corrected timing: 1.78 against 0.78 ms per iteration.
- L2 measured 0.083 px (ECC against p*) and 0.081 px (ECC against IC), against 0.05 px. Test (scratch
  `diag_smoke3.py`, the same 20 templates): with ECC's Gaussian prefilter at 5 x 5 (OpenCV's default, used in L2)
  the median is 0.083 px, at 3 x 3 0.052 px, switched off 0.026 px. Cause: the prefilter, applied to a 96 x 96 crop,
  changes the template near its border differently from the image it is matched against. Post hoc L2b records the
  run without the prefilter. Open.
- X2b (post hoc, pyramid from level 2) failed too: 0.95 against 1.00. Test (same script, all 20 pairs at contrast
  0.12, starting levels 4, 3, 2 and 1): pair 1195 fails from levels 4 and 3 and succeeds from 2 and 1; pair 1060
  succeeds from 4 and 3 and fails from 2 and 1 (0.74 m); pairs 1030, 1105 and 1270 fail only from level 1. This
  corrects the cause written for X2 after run 2 (self-correction): the coarse levels are not the problem by
  themselves. At this signal-to-noise ratio the result depends on where the pyramid starts, and no single start
  works for every pair: a short pyramid loses the 0.3 to 1 m of motion between KITTI frames, a tall one can lock
  onto noise at 77 x 23 px. Both open.

## 2026-12-17 smoke run 2: L2, L3, L4 and X2 failed (causes found by tests; L3 and X2 open, checks unchanged)

- L2 (ECC within 0.05 px of p*) measured 135.4 px. Test (scratch `diag_l2.py`): ECC on the unwarped image returns
  M = [[0.999, 0.000, 352.06], [-0.001, 0.995, 142.23]] for a crop at (352, 142), which is right, and my conversion of
  M to the course's centred parameters wrote `A @ (o - c)` where the algebra gives `A @ (c - o)`; on the identity that
  is 2 (o - c) = (-96, -96) px, a corner error of 135 px. Cause: the instrument, not ECC. Fixed in `ecc_warp`; the
  check is unchanged. The same test shows ECC with its default 5 x 5 prefilter leaves a 0.5 % scale on the identity
  (about 0.2 px at the corners), which the next run will measure against the 0.05 px bound as written.
- L3 (FA and IC steps agree within 0.1 for starts up to 1 px from the solution) measured 0.141, 0.151, 0.160 at
  0.25, 0.5 and 1 px, rising to 0.248 at 4 px. Test (scratch `diag_l3.py`, one KITTI template): 0.20 at 0.25 px with
  the affine p*, 0.22 with a pure translation, 0.05 after blurring the image by 2 px, 0.015 on an analytic smooth
  image. Cause: the floor comes from fine texture. Cubic resampling of a sharp KITTI image does not reproduce its
  finest detail, so the warped image's gradient differs from the template's even at the solution, and Baker and
  Matthews' proof assumes T(y) - I(W(y; p)) is O(dp) (pdf p. 14). Both algorithms still converge to the same warp
  (L1) equally often (L5). The 0.1 bound assumed the resampled image equals the template, which is not true for
  this texture. Post hoc L3b records the blurred-template test. Open.
- L4 (IC at least 1.5 times cheaper per iteration) measured 2.20 against 2.18 ms. Test (scratch `diag_l4.py`):
  timing 1 and 11 iterations separately gives a setup of 11.3 ms (FA) and 16.3 ms (IC) per call and 1.44 against
  0.89 ms per extra iteration. Cause: the instrument divided whole calls by 10, and the per-level setup (Scharr
  filtering of the whole 1241 x 376 image, done twice by IC, which also filtered an image it never used) outweighs
  ten iterations. The timing now subtracts the 1-iteration call; IC no longer filters I, and keeps Baker and
  Matthews' precomputed Hessian (their Fig. 4, steps 3 to 6) while every template pixel is inside the image. The
  check is unchanged.
- X2 (prediction: at contrast 0.12 with 2 grey levels of noise, direct at least as often right as features)
  measured 0.95 against 1.00: one pair of 20. Test (scratch `diag_x2.py`, pair 1195): the failure is 0.204 m and
  0.205 deg; the same pair succeeds without the noise (13 mm), and with the pyramid starting at level 2 instead of 4
  (13.5 mm); started at the true (a, b) it fails the same way. Cause: at this signal-to-noise ratio the coarsest
  levels (155 x 47 and 77 x 23 px) settle in a wrong minimum that the finer levels cannot leave. Post hoc X2b records
  the level-2 run. Open.
- Penalty entry (own error, answerability): the pre-registration says 20 pairs resolve success rates to about 0.1,
  and X1 and X2 were then written with no margin, so a one-pair difference decides them. Detectable before the first
  smoke run from the pre-registration itself. Cost about 0.2 h, no commits. The checks stand as written.
- B1 passed with the pyramid's 50 % offset beyond the largest offset tested (32 px), so its ratio is reported as
  "more than" the measured lower bound.

## 2026-12-17 smoke run 1: crashed in part A (fixed in the library before any result; no check changed)

- The first smoke run stopped in `direct.align_affine` with `LinAlgError: Singular matrix`, inside the basin trials
  (inverse compositional, one pyramid level). No check had been evaluated.
- Test: `tests/test_direct.py::test_align_affine_stops_when_the_template_leaves_the_image` starts the warp 500 px
  away, so every template pixel falls outside the image; both algorithms raised the same error. Cause: a diverged
  warp (a 32 px start without a pyramid can run away) left no pixels, and the normal equations were solved anyway.
- Fix: `align_affine` stops and returns its current warp when fewer than a tenth of the template's pixels remain
  inside the image (the trial then counts as not converged); `align_se3` stops a level when fewer than 50 residuals
  remain. The test passes.
- Found on the way: 20 worker processes each started a multi-threaded BLAS (system time 16 min in a 1 min run).
  `validate.py` now sets one BLAS thread per process. No result depends on this.

### Chapter 12 (bundle-adjustment)

# Chapter 12 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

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
  agents' jobs; one Schur solve at 2400 points took 549 ms against 137 ms in smoke run 3.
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

### Chapter 13 (factor-graphs)

## Chapter 13: factor graphs, pose graphs and incremental smoothing

### R1 fails on manhattan (first smoke run, 2026-12-17)

- What failed: R1 required `gtsam.readG2o` to return no vertices for a file that has none (manhattan, M3500). It
  returned 3500. Measurements, keys and information matrices agreed (3.5e-18, 2.2e-16 relative)
- Test that found the cause: `scratchpad/ch13-fail/t_r1.py` printed the counts (factors 5453 = 5453, key mismatches
  0, values 3500). GTSAM 4.2's `dataset.cpp` (lines 536 to 541, read) inserts a vertex for every edge endpoint of a
  pure-odometry file, composing the measurements from the identity. The check's expectation was wrong, not the reader
- Post hoc: R1b compares those vertices with `graph.odometry_chain`
- Status: open (R1 stays failed until the course owner decides)

### B3 fails on all four benchmarks (first smoke run, 2026-12-17)

- What failed: slamkit's `exact=False` Gauss-Newton and GTSAM's `GaussNewtonOptimizer`, both from slamkit's exact
  optimum, differed by 6e-4 m (intel), 5e-3 m (manhattan), 4e-4 (sphere2500) and 1e-5 m (parking-garage), against a
  threshold of 1e-6; KITTI A passed at 1.0e-6 m
- Tests that found two causes:
  - `ch13-fail/t_b3_iters.py`: GTSAM's optimizer ran one iteration and stopped with "error increased". From the
    exact optimum the approximate step raises the cost, and GTSAM's convergence test treats a rise as convergence.
    `ch13-fail/t_b3.py` ran GTSAM one iteration per optimizer call: on sphere2500 the two fixed points then agree to
    2.7e-13
  - `ch13-fail/t_b3_chart.py`: GTSAM 4.2's Pose2 `BetweenFactor` residual is (x, y, theta) of Z^-1 Ti^-1 Tj, equal to
    it to 1e-16 on random poses and different from Log by up to 0.5; Pose3's is Log. Source: `Pose2.cpp`,
    `ChartAtOrigin::Local`, lines 111 to 121 (read at tag 4.2.0). On SE(2) GTSAM minimises a different cost, so B3's
    expectation was wrong there too
- Post hoc: B3b runs GTSAM without the early stop and gives slamkit GTSAM's Pose2 residual
- Status: open

### A measurement that looked wrong: online iSAM2 worse than dead reckoning (smoke, seed 0)

- Not a check. In the smoke run the online iSAM2 error (9.12 m RMS) exceeded dead reckoning (7.47 m), and the
  smoothed error (7.48 m) did not improve on it
- Test: `ch13-fail/t_online.py`. At each loop closure the dead-reckoned pose of the revisited frame was further from
  the truth than the dead-reckoned current pose (6.60 m against 4.66 m at 382 to 2432); the closure ties the present
  to the worse estimate. Over 20 other seeds the smoothed error is below dead reckoning in 20 of 20 (mean 4.03 m
  against 11.37 m), the online error in 20 of 20 (6.72 m). Seed 0 is an unlucky draw, not a bug
- Action: validate.py reports the 20-seed means beside seed 0

### Design error found before the full run: the 1000-frame lag

- Not a check. The text said a lag of 1000 frames reaches most loop closures. `ch13-fail/t_spans.py`: on the full
  graph B only 8 of 42 loop closures span less than 1000 frames (spans 932 to 4449), and none in the smoke cut. The
  text was corrected to the measured count

### I2 fails in the full run (2026-12-17)

- What failed: the log-log slope of a batch Levenberg-Marquardt solve per step, warm-started from iSAM2's estimate,
  was 0.60 against a bound of at least 0.7 (iSAM2's slope, -0.00, passed). The smoke run had passed at 0.73
- Tests that found the cause: `ch13-fail/t_i2.py` timed one linearise + eliminate of the graph so far at the same 25
  steps: slope 1.00. `ch13-fail/t_i2b.py` repeated validate.py's measurement with the LM iteration count: from step
  87 to step 1470 LM made 0 iterations, because iSAM2's estimate of a chain without loop closures is already the
  optimum, and LM spent its time on rejected trial solves while raising its damping (about thirteen solves by the time ratio) (77 ms at step 1470
  against 5.8 ms for one solve); after the first loop closure it makes one or two iterations (14 ms at step 1774). The
  measured quantity was LM's rejection loop, not the cost of a batch solve, and its count changes by about ten times
  across the range
- Three full runs gave batch LM slopes of 0.60, 0.54 and 0.69, all below the bound; the slope of one linearise +
  eliminate was 1.00 (test), 0.96 and 1.13
- Post hoc: I2b checks the slope of one linearise + eliminate against I2's bound
- Status: open

### Chapter 14 (robust-backends)

## Chapter 14: outliers and robust back ends

### M2 fails in the smoke run (first smoke run, 2026-12-17)

- What failed: M2 requires the fraction of true loop-closure pairs whose PCM statistic exceeds the 99 % gate to lie
  in [0.5, 2] % over 20 KITTI noise draws (seeds 1 to 20). The smoke cut (250 keyframes, 13 loop closures, 78 pairs
  per draw) gave 0.45 % of 1560 pairs, mean statistic 5.68 against 6 expected
- Test that found the cause: `scratchpad/ch14-fail/t_m2.py` repeated the measurement on the same cut with 2000 fresh
  noise draws (seeds 1000 to 2999). Mean statistic 5.98 (6 expected), 1.01 % above the 99 % gate, 9.93 % above the
  90 % gate; per-pair means 5.82 to 6.21 against a sampling spread of about 0.08. With the noise scaled down ten
  times the numbers are the same (5.98, 1.00 %), so the first-order covariance is not the cause. Cut into 100
  independent blocks of 20 draws, M2's own statistic has mean 1.01 % and spread 0.70 %, and 24 % of the blocks fall
  below 0.5 %. The pairs inside one draw share the same odometry noise, so 1560 pairs carry far less information
  than 1560 independent samples. The covariance is right; the check, as written, fails about one time in four on
  this cut
- Post hoc: none added to validate.py; the 2000-draw numbers above are reported beside M2 in the chapter
- Status: open (M2 stays failed in the smoke run until the course owner decides)

### P1 fails in the smoke run: switchable constraints on M3500 leave X* at every ratio, 1 % included

- What failed: P1 asks switchable constraints (Xi = 1) on M3500 with random false loop closures up to 30 % to end
  within 0.1 of X*, the least-squares optimum without false closures. Smoke cut (1000 poses): every seed at every
  ratio failed, largest deviation 13
- Test that found the cause: `scratchpad/ch14-fail/t_p.py` with no false loop closures at all. SC from dead reckoning
  ends 10.2 from X* with 144 of 405 true loop closures above the gate; from X* itself it moves 4.05 away and rejects
  63. Its cost there is 139.8 against 264.1 at X*, and Geman-McClure with c^2 = 1 (the same cost, check K2) behaves the
  same (4.27 from X*, cost 140.3). `ch14-fail/t_p2.py` (c) repeated it in GTSAM: LM with GemanMcClure(1) noise models,
  started at X*, moves 3.71 and lowers GTSAM's error from 266.3 to 140.8. With Phi = 1 the minimum of the SC cost on
  this graph is not X*, false closures or not, so P1's threshold measures the kernel's bias on true loop closures. The
  1 % result equals the 0 % one (10.2, 144 rejected)
- The 62 solves that stopped at the 300-iteration cap were mostly SC on M3500. `t_p2.py` (b) ran one of them (5 %,
  seed 2) to convergence: 324 iterations, the same deviation (12.7) and cost to 2e-6 relative. The cap is now 1000
  for every solve (a runtime setting, no check changed)
- Post hoc: P1b measures SC's distance from its own answer on the graph without false closures, from the same start
- Status: open

### P2 fails in the smoke run: GNC-TLS on intel keeps a false loop closure at 1 % and 5 %

- What failed: GNC-TLS from dead reckoning on intel (600 poses) ended more than 0.1 from X* at 1 % (all three seeds),
  5 % (two), 30 % and 40 % (one each); 10 % and 20 % held
- Test that found the cause: `ch14-fail/t_p.py` and `t_p2.py` (a). In each failing case one false loop closure is kept
  at weight 1 and the final cost (76.9 at 1 %, seed 0) is above that at X* (15.0): the continuation, not the cost,
  went wrong. The first least-squares solve absorbs that closure: its chi2 there is 2.61 (seed 0) and 0.27 (seed 1),
  below the band where the TLS weight is 1 at the starting mu (5.23 and 6.38), while the solve is 17 m and 10 m from
  X*. GNC never reconsiders a closure whose weight starts at 1 and whose residual the trajectory has already absorbed.
  It can absorb it because intel's loop information is weak against its odometry: true loop closures have mean chi2
  0.03 at X*, a hundredth of what calibrated noise gives, so least squares bends the trajectory to fit a false closure
  at little cost. Removing the cost-change stop changes nothing: the weights were already 0 or 1
- Status: open

### A runtime change that was not neutral: GNC with loose inner solves (second smoke run)

- Not a check. To fit the full run in time, GNC's inner least-squares solves were stopped at a step of 1e-4 or 20
  iterations (then one solve to 1e-6). The second smoke run added a P2 failure (intel, 20 %, seed 0, 12.7 from X*)
- Test: `ch14-fail/t_p2fast.py` ran GNC-TLS on four intel graphs with both settings. At 20 %, seed 0, the tight solves
  keep no false closure and end 5e-8 from X*; the loose ones keep one and end 12.7 away. On the other three graphs both
  agree. Stopping an inner solve early leaves a false closure's residual partly absorbed, which is the failure P2 already
  shows; Yang et al. solve the variable update to optimality. The setting was reverted (1e-6, 100 iterations)
- P1b, added after the first smoke run, failed in the second: from dead reckoning, switchable constraints with false
  closures end up to 6.9 from their own answer without them. So on M3500 the false closures do move SC, on top of the
  bias that P1's ledger entry describes

### P3 fails in the smoke run: DCS on intel accepts a group of 20 false closures

- What failed: DCS on intel, grouped false closures at 10 %, seed 0: 0.40 from X*
- Test that found the cause: `ch14-fail/t_p.py`. From dead reckoning and from X* DCS converges to the same answer, which
  keeps all 20 closures of one group (and rejects no true one). Its DCS cost there is 19.8, against 38.8 at X*. The
  DCS cost prefers the group: the group is consistent with the odometry and, under intel's weak loop information,
  outweighs the true closures it contradicts. Not a solver failure
- Status: open

### Design error found in the full run: the 0.1 threshold assumed that a perfect rejector returns X*

- Not a check by itself, but it bears on every "holds" in the chapter. The answerability note (A0) said a method that
  drops every false loop closure and keeps every true one returns X* to solver tolerance. On the full KITTI 00 graph
  2.4 % of the true closures (2 of 82) already exceed chi2_6(0.99) at X*, so the rejection rule drops them under any
  method, and the fold experiment shows GNC-TLS and PCM rejecting 3 and 4 true closures and ending 0.94 m from X* with
  the false closure rejected. On this graph, 0.1 m from X* is out of reach for a method that uses the 99 % gate
- Detectable before the first run: X*'s own loop chi2 is computed in the loading step. The smoke cut (13 closures, none
  above the gate) could not show it
- Post hoc: the dev0 distance (from the method's own answer without false closures) and the break table built on it
- Status: open

### Penalty: P1 was built without its 0 % row

- P1 compares a method's answer with the least-squares optimum. Whether SC's own optimum coincides with it on M3500
  without false closures was not computed before the check was written, although the answerability note (A0) names
  the 0 % row as the measure of exactly that bias. One SC solve from X* on the clean graph would have shown it

### Penalty: M2's band was set without computing its false-fail rate

- The answerability rule asks for the instrument floor before a check is built. M2's band was chosen without
  computing the spread of a 20-draw fraction under correlated pairs. The error was detectable before the first run
  (the commit-free working copy of validate.py at its first smoke); about 20 minutes of work went into it
- Credit is for a reviewer to grant, not this ledger

### Continuation by a second writer (2026-12-17, evening): state found, and what was checked

- State found: smoke FAIL (M2, P1, P2, P3, P1b), no results.json, the text with placeholders for the sweep, the
  initialisation study, the lab narrative and the check outcomes. The scratch tests the entries above cite
  (`ch14-fail/t_m2.py`, `t_p.py`, `t_p2.py`, `t_p2fast.py`) were in the first writer's session scratchpad and no longer
  exist; their numbers cannot be re-run from this folder. Without version control there is no way to confirm that no
  threshold changed between runs; the docstring's list of changes and the thresholds in `validate.py` agree with the
  checks table in the text and with the first smoke's `results.smoke.json` names and bands
- `validate.py` was newer than `results.smoke.json` (13:48 against 13:47), so the smoke was re-run before the full run
  with no change to the script

### P1b fails in the smoke run: the cause is a flat, many-minimum SC cost on M3500, not accepted false closures

- What failed: P1b (post hoc) asks SC on M3500 from dead reckoning to end within 0.1 of its own answer on the graph
  without false closures. Second smoke: 14 of 15 (ratio, seed) cases above 0.1, largest 6.9
- Test that found the cause: `scratchpad/ch14-fail2/t_p1b.py` (this writer's session) on the smoke cut (1000 poses),
  three failing cases (1 % seed 1, 5 % seed 0, 10 % seed 2), graphs rebuilt with `make()`'s seeds. In all three SC
  accepts no false closure (smallest false-closure chi2 at the answer 4761, 8254, 22028; gate 11.3). Its final cost is
  higher than that of its clean answer evaluated on the same graph (143.7 against 141.1; 151.5 against 149.6; 169.7
  against 161.6), so the cost does not prefer the false closures: the solve from dead reckoning stops in a different
  stationary point. Started from the clean answer itself, SC on the graph with false closures moves 2.0, 2.6 and 1.4
  and lowers its cost, with every false closure still rejected. On the clean graph alone, the clean answer is a
  stationary point when the switches start at s* (no move in 2 iterations), but restarting the same poses with every
  switch at 1 moves 0.79 to a lower cost (139.12 to 138.52). SC with Xi = 1 on M3500 has many stationary points within
  a few units of each other, and which one a solve reaches depends on the path; the near-zero gradients of rejected
  false closures are enough to change it
- Consequence for the text: on M3500, SC's distance from X* or from its own clean answer measures the start and the
  path, not outlier rejection; the rejection counts (precision and recall) are the measure that holds
- Status: open

### Full run (2026-12-17, 45 min on a machine shared with other runs, load average about 44 on 32 cores)

- Smoke re-run first: SMOKE FAIL with the same checks and the same values as the first writer's last smoke (only
  timings differed). Full run: K1, K2, G1, G2, M1, M2, M2b, P4 pass; P1, P2, P3, P1b fail. M2, which failed the
  smoke, passes on the full graph (0.78 % of 66420 pairs); its smoke failure is explained above and the full pass does
  not close it. Seven solves stopped at the 1000-iteration cap (GM and SC on M3500 at 20 to 40 %); the run raised no
  warning. Over the 20-minute target because of the shared machine; the smoke took 10 min against 15 min earlier

### P3 fails in the full run: DCS on intel at 70 % ends 0.11 from X* without accepting anything

- What failed: DCS on intel, 70 % random seed 1 and 70 % grouped seeds 0 and 2: 0.107 to 0.25 from X* (threshold 0.1)
- Test that found the cause: `scratchpad/ch14-fail2/t_full_p2p3.py`. In the two cases run, DCS accepts no false
  closure and rejects no true one, ends at the same answer from dead reckoning and from X*, and its DCS cost there is
  below the cost at X* (2770.04 against 2770.05; 2769.44 against 2769.48). The weight of a rejected closure is small
  but not zero (4 Phi^2 / chi2^2 in the tail), and 1832 of them pull the answer by about 0.1 against intel's weak true
  closures. The cost's minimum moved, not the decision
- Status: open

### P2 fails in the full run at 10 %, 30 % and 40 %: two different causes

- What failed: GNC-TLS on intel from dead reckoning, random, (10 %, seed 0), (30 %, seed 1), (40 %, seed 0); largest
  8.3 from X*. The smoke's failing cases (1 %, 5 %) hold on the full graph
- Test that found the cause: `t_full_p2p3.py`. At 10 %, seed 0, GNC keeps one false closure whose chi2 after the first
  least-squares solve is 3.7, above the edge of the weight-1 band at the starting mu (0.25), so the smoke's explanation
  (absorbed below the band) does not apply. The final truncated cost is lower than at X* (515.2 against 516.0): the TLS
  cost itself prefers keeping that closure, which intel's weak loop information makes cheap to fit. At 40 %, seed 0,
  GNC keeps two false closures and ends with a cost above that at X* (2990.8 against 2989.2): there the continuation,
  not the cost, failed. The 30 % case was not run
- Status: open

### Chapter 18 (imu)

# Chapter 18 ledger

## 2026-12-17 B1 static gyro bias: smoke FAIL, open

- Criterion (written before the run): on every ground window and axis, |mean(w) - mean(b_g ground truth)|
  <= 3 u + 7.3e-5 rad/s, u = AD(T_w / 9) / 3.
- Result: 10 of 15 window-axes outside the bound; largest difference 5.49 mrad/s (V2_01 start, y), 1.74 times its
  bound. The smoke run (V2_01 only) failed the same way; work stopped until the tests below.
- Test 1 (cause of the large differences): the mean body rate over each window from the ground-truth orientation,
  Log(R_start^T R_end) / T. The "ground" windows are not still: the ground truth turns by 0.09 to 0.83 deg inside
  them, up to 4.9 mrad/s (V2_01 start, y), and the IMU sees the same rate. The criterion assumed the true rate was zero.
  After subtracting the ground-truth rate the largest residual is 1.40 mrad/s (1.6 % of the 85 mrad/s bias).
- Test 2 (whether the bound is too tight): the window Allan deviation at T/4 and T/3 follows the white-noise
  extrapolation from T/9 (V2_01 end, y: 0.36 against 0.39 mrad/s), so u is not underestimated. Two window-axes stay
  outside the bound after test 1; the y residual is negative in all five windows (-0.24 to -1.40 mrad/s). Its cause
  is not found. Candidates not tested: temperature-dependent bias, and a ground-truth bias fitted in flight that
  absorbs scale-factor or g-sensitivity terms.
- Not done: the window and the bound were not changed. The rotation-corrected residual is recorded as a post hoc
  diagnostic, not as a check.
- Open: the owner decides whether to waive B1 or ask for a new criterion (for example one with the ground-truth rate
  subtracted, and a stated allowance for the y offset).
- Cost: about 20 minutes. Detectable before the run: yes, partly, by computing the ground-truth rotation over the
  windows during the answerability check.

## 2026-12-17 S1 strapdown against GTSAM: full-run FAIL, open

- Criterion (written before the run): after 1 s, position within 1 mm, velocity within 1 mm/s, rotation within
  1e-4 rad of GTSAM's PreintegratedImuMeasurements + predict.
- Result: position 0.088 mm and velocity 0.34 mm/s pass; rotation 1.3e-4 rad fails (63 segments; the smoke run on
  V2_01 passed at 8.5e-6 rad, because V2_02 and V2_03 rotate faster).
- Test: integrate the same segments with each sample split into two and four half-steps. The gap halves each time
  (ratio 2.000), so it is a first-order discretisation difference: GTSAM 4.2 integrates the rotation in the tangent
  space (theta + J_r^-1(theta) w dt), slamkit as a product of exponentials. slamkit's rotation equals scipy's product
  of the same constant-rate rotations to 5e-15 rad. My 1e-4 bound was a guess, not derived.
- Post hoc check PS1 records the test. S1 stays failed as written.
- Cost: about 10 minutes. Detectable before the run: yes, by reading TangentPreintegration.cpp before writing the bound.

### Chapter 19 (preintegration)

# Chapter 19 ledger

No check has failed, in the smoke run (2026-12-17, first 10 s of the V2_01 flight) or in the full run (2026-12-17,
515 intervals). Nothing is open.

Changes after the first full run, none to a check or threshold: diagnostic values (not checks) were added for the
J_r(theta) mapping (medians over all 0.5 s intervals replaced a value from the first interval only) and for the sign
of J_r^-1 printed in Forster et al. eq. 9. Smoke and full run were repeated after the change; both pass.

Changes after looking at the rendered page, none to a check or threshold: figure labels moved into legends (they
overlapped the curves), the tilt angle in the residual figure is read from chapter 01's results.json instead of a typed
0.54, and the interactive readout interpolates the curves in log-log the way validate.py does (it showed the nearest
grid point, 0.60 sigma at the EuRoC bias against 0.55 in the table). Smoke and full run were repeated after the change.

### Chapter 22 (continuous-time)

# Chapter 22 ledger

## 2026-12-17 L4, L5, L6 predicted gyro floor: smoke FAIL (L4, L5, L6), full-run FAIL (L5, L6), open

- Criterion (written before the run): the gyro residual equals a floor predicted from the gyro spectrum the spline
  cannot follow plus the Vicon noise carried through the fit, with the Vicon noise taken as white at the robust
  (median-absolute-deviation) level of its 4th differences. L4: each axis within 0.8 to 1.25 at dt = 0.1 s. L5: every
  knot spacing within 0.67 to 1.5. L6: below 5 Hz at most 1.5 x the prediction.
- Result, full run: L4 passes (1.21, 1.19, 1.13). L5 fails at short spacings: measured / predicted 1.55 at 0.02 s,
  falling to 1.00 at 0.5 s and above. L6 fails: 47.0 mrad/s below 5 Hz against 1.5 x 24.1. The smoke run (first 40 s)
  failed L4 as well (1.27 on x). Work stopped after the smoke until the tests below.
- T1: the Vicon rotation noise is heavy-tailed (kurtosis 5.5, 6.3, 10.2 against 3 for a Gaussian); its RMS is 1.2 to
  1.4 times the robust level the prediction used.
- T2: the clock offset fitted on separate 10 s chunks stays within 0.211 to 0.214 s; no drift.
- T5: Vicon noise does not grow with the angular rate (2.5 to 3.1 mrad per axis from 0 to 0.8 rad/s), so timestamp
  jitter is not the cause.
- T6: the same pipeline fitted to the ground-truth poses leaves 2 to 6 mrad/s below 5 Hz, against 25 to 35 with the
  Vicon. The low-band disagreement is on the Vicon side. (The ground truth was estimated with this IMU, so this
  locates the error and does not check the gyro.)
- T7 (the cause): the Vicon-minus-ground-truth orientation equals white noise above 5 Hz but carries 2.9, 3.9,
  1.7 mrad between 0.2 and 5 Hz, against 0.9 mrad if white. 2 pi f times that difference gives 26, 38, 20 mrad/s,
  and the gyro residual in the same band is 27, 39, 19 mrad/s. The prediction modelled the Vicon error as white; it
  is coloured below 5 Hz. Post hoc check P1 records this; it passes.
- Not done: the thresholds and the noise model in the checks were not changed.
- Open: the owner decides. Which reference carries the 2 to 4 mrad low-band error, the Vicon (marker model) or the
  ground truth's batch fit, is not separated by this data: the gyro agrees with the ground truth, but the ground
  truth was fitted to that gyro.
- Cost: about 45 minutes. Detectable before the run: yes, by computing the Vicon-minus-ground-truth orientation
  spectrum during the answerability check instead of only the Vicon's own 4th differences.

## 2026-12-17 L7 accelerometer below 5 Hz: smoke FAIL, full-run FAIL, open

- Criterion (written before the run): 3-axis RMS accelerometer residual below 5 Hz at most 1.5 x sqrt(motion term +
  Vicon position noise + (g sin 0.54 deg)^2).
- Result: 0.229 m/s^2 against 1.5 x 0.119 (full run); smoke 0.273 against 1.5 x 0.128.
- T9 (the main cause): the Vicon-minus-ground-truth position between 0.2 and 5 Hz is 0.7, 0.7, 0.8 mm against
  0.05 mm if white; differentiated twice it is 0.20 m/s^2 (3 axes), most of the 0.229 m/s^2 residual. Same cause as
  the gyro entry. Post hoc check P2 records it; it passes.
- T8: fitted to the ground-truth poses, 0.155 m/s^2 remains below 5 Hz, so about 0.13 to 0.16 m/s^2 is not explained
  by the Vicon. A linear regression of that remainder on the predicted specific force removes little (0.107, 0.057,
  0.085 left of 0.109, 0.060, 0.092). Cause not found; candidates not tested: accelerometer scale factor and axis
  misalignment, rotor-induced vibration rectification.
- Open: the owner decides.
- Cost: about 15 minutes. Detectable before the run: partly, as above.

## 2026-12-17 L2 frame rotation from the gyro: full-run FAIL (smoke passed), open

- Criterion (written before the run): the rotation fitted between the spline's angular velocity and the gyro agrees
  with the constant rotation between the converted Vicon and the ground-truth orientation within 0.5 deg, and differs
  from vicon0/sensor.yaml by more than 1 deg.
- Result: 0.757 deg on the full record (smoke, first 40 s: 0.333 deg). The second half of the criterion passes: the
  yaml rotation is 3.68 deg (gyro) and 3.33 deg (ground truth) from the estimates.
- T10: on five 20 s chunks the ground-truth rotation is constant to 0.03 deg while the gyro estimate moves by 0.40 to
  1.54 deg from it. The scatter is in the gyro-side estimate.
- T11 (the cause): an unconstrained linear fit gyro = A omega + b has singular values 0.994, 0.981, 0.910. A 9 % loss
  along one direction is errors-in-variables attenuation: the regressor (the spline's rate) carries the coloured
  low-band Vicon error of the first entry, about 39 mrad/s on y against a 138 mrad/s signal on that axis,
  1 / (1 + 0.28^2) = 0.93. With the ground-truth poses as regressor (T6) the same estimator recovers the rotation to
  0.17 deg.
- Recorded as post hoc diagnostic values (l2_chunk_*, l2_scale_sv), not checks. L2 stays failed as written.
- Cost: about 15 minutes. Detectable before the run: yes, once T7 was known.

## 2026-12-17 library bug found by the full run (fixed, not a check)

- The first full run stopped with a singular normal matrix in slamkit.spline.fit_so3 at dt = 0.02 s. knots_for
  started the knots at the first sample; when the record is just longer than a whole number of segments, the last
  segment holds samples only near u = 0, where the last control point's weight u^3/6 vanishes. The smoke record's
  length happened to avoid it. Fix: centre the knot range on the data. tests/test_spline.py has a case that fails on
  the old placement (condition number 9.2e8). Smoke and full runs were repeated after the fix.

## 2026-12-17 exercise.py --reference did not agree (harness bug, fixed, not a check)

- The first `exercise.py --reference` run disagreed on two of three angular-velocity values (z: -0.02487 against the
  book's -0.02495 rad/s, tolerance 2e-5).
- Test: evaluating the same spline with clock offsets from 0.21390 to 0.21410 s reproduces the book's values at about
  0.21403 s and the reader's at 0.21400 s. validate.py wrote the reference values with the unrounded offset;
  exercise.py reads the offset rounded to 0.1 ms from results.json. At this point of the flight 0.03 ms of offset
  moves omega by about 1e-4 rad/s.
- Fix: validate.py computes the exercise reference with the rounded offset. Tolerances unchanged. Smoke and full runs
  repeated.

### Chapter 23 (wheels-legs-gnss)

# Chapter 23 ledger

## 2026-12-17 M1 GTSAM marginals against the closed form: smoke FAIL, full-run FAIL, open

- Criterion (written before the run): scenario T (translation noise only), GTSAM Marginals at a fix node mid-way
  through the steady region and 5 frames later, translation variance per axis within 2 % of the discrete closed forms
  1/(2/P- + 1/r) and (P+ + 5 q)/2.
- Result (smoke, frames 0..2999): 0.03399 against 0.03161 m^2 (ratio 1.075) and 0.03378 against 0.03164 m^2.
- Test 1 (rotation sigma or path shape): the same graph with the odometry rotation sigma at 1e-5 and at 1e-7 rad, on
  KITTI 00 and on a straight synthetic path of the same step length. The sigma changed the ratio by 0.001; the path
  changed it (KITTI 1.075, straight 1.027). So neither the "known rotation" sigma nor a bug in the closed form explains
  most of it.
- Test 2 (orientation of the whole trajectory): the same graph with a prior that pins the orientation of pose 0
  (1e-8 rad) and leaves its position free. Ratio 1.011 at the fix node and 1.020 at the gap middle, against 1.075 and
  1.265 without the pin; the graph's orientation sigma of pose 0 without the pin is 0.85 to 1.35 mrad. Cause: the
  closed form assumes the absolute orientation is known. A graph with only relative odometry and position fixes must
  estimate the orientation of the whole trajectory from lever arms between noisy fixes, and that uncertainty times the
  distance from where the orientation is best known adds variance. It is the weak end of the gauge freedom that
  section "The end of gauge freedom" removes in rank only.
- Test 3 (the remainder after the pin): pinned orientation with the relative rotation sigma at 1e-5 and 1e-7 rad, and
  with LM tolerances of 1e-14. 1e-7 gives ratios 1.0000 at all three nodes; the LM tolerance changes nothing.
  The rest is the 1e-5 rad per frame rotation sigma, which the closed form treats as zero.
- Full run (all 4541 frames): 0.03348 against 0.03161 m^2 (ratio 1.059) at node 2920 and 1.059 at node 2925.
- Not done: the criterion, the nodes and the 2 % bound were not changed. Post hoc checks PM1 and PM2 record tests 2
  and 3.
- Cost: about 25 minutes. Detectable before the run: yes, by asking what the closed form assumes known that the graph
  does not, before writing a 2 % bound on a model comparison.

## 2026-12-17 O1 outage in scenario T: smoke FAIL, full run PASS, open

- Criterion (written before the run): real-time RMS at frame 1299 within 15 % of sqrt(3 (P+ + q t)), and smoother RMS
  at the gap middle within 15 % of sqrt(3 x smoother_gap).
- Result (smoke): real time 0.932 against 0.891 m (passes alone); smoother 0.573 against 0.495 m (ratio 1.16).
- Cause: the same as M1. The graph's own variance at the gap middle is 1.265 times the closed form with the
  orientation free and 1.020 with it pinned (M1, test 2). In a 510-frame gap the lever arm of an orientation error is
  longest, so the gap middle shows it most.
- Full run: real time 0.960 against 0.891 m, smoother 0.551 against 0.495 m (ratio 1.11), inside the bounds. On the
  full sequence the orientation is better determined (more fixes, longer lever arms), so the excess is smaller; the
  check passes for that reason, not because the closed form covers the orientation term.
- Open: the owner decides whether to waive O1's smoke failure or ask for a closed form that includes the orientation uncertainty.

## 2026-12-17 PM1 (post hoc) pinned orientation: smoke FAIL, full run PASS, open

- Criterion (written after M1 failed, before PM1's first run, with M1's 2 % bound): with the orientation of pose 0
  pinned, the marginals at M1's nodes and at the gap middle within 2 % of the closed forms.
- Result (smoke): 1.0113, 1.0101 and 1.0202. The gap middle is 0.02 % over the bound. I set the bound knowing that
  test 2 had given 1.020 on the smoke frames, which is the mistake: a post hoc check built on a number already seen.
- Cause: test 3 under M1 (the 1e-5 rad relative rotation sigma). PM2 records it (ratios 1.00000 to 1.00002, smoke
  and full run).
- Full run: 1.0182, 1.0182 and 1.0187, inside the bound.
- Cost: about 5 minutes.

### Chapter 24 (registration)

# Chapter 24 ledger

## 2026-12-17 R1 and R6 FAIL in the smoke run, open

Both checks were written before the first run and are left as written. Work stopped until a test found each cause.

- R1 (a known transform of scan 0, exact correspondences: NDT must land within 0.02 m and 0.1 deg): 0.022 m and
  0.017 deg. Test: with 10 times the iterations and tol 1e-13 the answer does not move (0.02221581 m both times), so
  the solver has converged; the NDT score is lower at the result (-432.55) than at the true pose (-431.95), and its
  finite-difference gradient at the true pose is not zero. The minimum of the NDT cost itself is displaced from the
  truth, because each point is scored against cell Gaussians, not against the surface it came from. My 0.02 m bound
  was a guess, not derived. Post hoc check P1 records the score comparison.
- R6 (Monte Carlo spread of the point-to-plane estimate along the weakest direction must be within 0.67 to 1.5 times
  sigma / sqrt(lambda_min)): ratio 2.29 at sigma = 0.05 m. Tests: on a synthetic planar room with exact planes the
  ratio is 1.10 (weakest) and 1.26 (strongest direction), so the formula and the code hold where the model holds.
  On the KITTI pair the change of the re-associated point-to-plane residual has a standard deviation of 1.46 sigma at
  sigma = 0.05 m and 3.3 sigma at sigma = 0.01 m: re-association against a 0.5 m-voxel target of surfaces that are not
  planes adds residual noise of its own, which the "residual noise = sigma" model leaves out. Post hoc check P6
  repeats the comparison with the measured effective noise (76 mm): ratio 1.51, which still fails its 1.5 bound and
  stays failed. Three further tests, 300 runs each, on the same pair: the robust spread (MAD) gives the same ratio as
  the standard deviation (2.16 against 2.13), so it is not a few outliers; a sandwich covariance with per-point
  residual variances predicts 4.47 mm against 7.13 mm measured, so it is not unequal noise between points; with the
  associations held fixed at the converged pose, the spread is 0.98 times sigma / sqrt(lambda_min), associating once
  with the noisy points gives 1.64, and full ICP (re-associating every iteration) gives 2.13. The prediction is exact
  for the Gauss-Newton step; the excess is added by the association step. Post hoc check P6b records the
  fixed-association ratio.
- Cost: about 20 minutes. Detectable before the run: R1 yes, by evaluating the NDT gradient at the truth once; R6
  partly, by asking what noise a re-associated residual carries.
- Open: R1 and R6 stay failed as written. The owner may waive them and accept P1 and P6, or ask for new criteria.

## 2026-12-17 full run, outcomes

- R1 and R6 fail in the full run as in the smoke run (NDT 0.022 m; R6 ratio 2.20). Nothing was changed to make them pass.
- P6 (post hoc): ratio 1.43 in the full run, 1.51 in the smoke run. It passes its bound only with more samples, so it
  is not counted as explaining R6; P6b (fixed associations, ratio 1.06) is.
- Skew: by the rule declared before the run the verdict is "undecided" (alpha* +0.43 at seam 180 deg, -0.24 at seam 0,
  gains 2.2 % and 1.1 %). After this outcome, and labelled as such, validate.py also records the residual at alpha = 1
  (+2.1 % and +4.7 % over the raw scans) and the per-pair alpha* (-0.54 to +2.52). These are reported as measurements,
  not as checks, and the verdict was not re-derived from them.
- Basin: the point-to-plane translation edge equals the largest translation in the grid (10 m); the text says so.
- Screenshot review found an unsupported sentence (successful basin runs "ended in a neighbouring minimum"; the video
  "is one of them"). The basin data show the opposite: all successful point-to-plane runs end within 0.06 deg of each
  other at 0.50 deg from ground truth, one shared minimum off the reference. The sentence was replaced by these numbers
  (new measurements basin_p2pl_re_*), smoke and full rerun, outcomes unchanged. The exercise pair (scans 0 to 1, 2)
  also lands 0.21 and 0.32 m from ground truth from either the identity or the ground-truth start; cause found
  later by a separate test (below).

Follow-up test, 2026-12-17: the exercise-pair gap is reference error, and the basin offset is ICP bias.

- The ground truth for frames 0 to 13 of KITTI 00 is a constant-velocity stretch: speed 8.294 m/s changing by at most
  0.002 m/s per frame and per-frame rotation equal to 1e-4 deg; only 3 % of the rest of the sequence is that steady.
- A stereo visual odometry using the cameras only (SIFT, stereo depth, PnP; no LiDAR) was first checked where the
  ground truth varies (frames 15 to 56: within about 1 % in |t| and 0.01 to 0.08 deg). On frames 0 to 13 it agrees
  with ICP to 3 to 9 cm and both show the car accelerating from 6.5 to 8.3 m/s, while the ground truth stays flat.
  Frame 0 to 1: VO 0.677 m, ICP 0.657 m, ground truth 0.860 m.
- Ruled out by a test each: the Velodyne frame conversion (camera and Velodyne ground-truth norms differ by 1.6 mm,
  and the VO in the camera frame shows the same shortfall), preprocessing (every variant leaves |t| between 0.64 and
  0.75 m), motion distortion (de-skewing moves the result by at most 0.03 m), the 0.205 deg vertical-angle
  correction of CT-ICP (moves it by 0.02 m). Over all 4540 consecutive pairs the median ICP error is 0.041 m; pairs 0
  and 1 are in the worst 0.6 %, and the error correlates with neither speed (r = 0.08) nor yaw rate (r = 0.10).
- The 0.50 deg basin offset on pair 1000 to 1001 has a different cause. There the VO matches ground truth to 0.008 m
  and 0.06 deg; the offset is roll about the forward axis and moves with the settings (0.24 deg with 0.2/0.3 m
  voxels, 0.25 deg with d_max 0.5 m, 0.70 deg with d_max 5 m), so it is the minimum of this ICP cost as
  preprocessed. The basin paragraph's earlier claim that the reference's error set the threshold was wrong and was
  corrected.
- Residual risk: the VO is course code checked against ground truth on frames where ICP and ground truth agree, not
  against a published VO. slamkit's conversion (eq-kitti-velo) is correct.

### Chapter 25 (lidar-2d)

# Chapter 25 ledger

One entry per failed check. Status stays open until the course owner closes it. Numbers below are from the full run of
2026-12-17. The smoke run uses the same stretch for the odometry, loops and graph and gave the same C6, C8 and C9
values; only the pair-based numbers (48 pairs in the full run, 12 in the smoke) differ.

## Answerability: C6 was set without measuring the reference floor (penalty entry)

- What happened: C6 was written to test a covariance of about 0.9 cm and 0.013 deg per step against KITTI ground truth
  without first measuring the ground truth's own step-to-step noise. A prototype run before the checks were fixed
  already held 3D ICP results against ground truth from which the floor could have been estimated
- Earliest point at which the failure was detectable: before the first smoke run (no commits; the prototype's 3D ICP
  comparison)
- Cost: about 1 h (two smoke runs and two diagnosis runs)
- Status: open, for review by the course owner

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

### Chapter 26 (lidar-3d)

# Chapter 26 ledger

Entries D1 to D3 are from development, before `validate.py` was first run. L1 is from the first smoke run, K1 from the full run. No git
commits were made for this chapter.

## K1 The devkit's rotational mean differs from slamkit's by 1.6e-4 relative (full run, open)

What failed: K1, bound 1e-4 relative, written before the run (the same bound chapter 02 uses). Full run: 3283
segments in both, translational means 4.9e-6 apart, rotational means 1.6e-4 apart. The smoke run (frames 0 to 1199)
passed at 5.5e-5.

Tests that found the cause (the course trajectory re-run with `validate.py`'s own `run("lo")`, then per segment):
1. The difference is not spread evenly. One segment, first frame 2720 and 100 m, carries most of it: devkit 8e-6 rad/m,
   slamkit 2.96e-5 rad/m.
2. The devkit (evaluate_odometry.cpp, `trajectoryDistances`) sums the ground-truth path length in float; slamkit sums
   it in double. In double, frame 2834 is 0.36 mm past the 100 m; in float it is not, so the devkit ends that segment
   at frame 2835. The course error over 2720 to 2835 is 9.9e-4 rad against 3.0e-3 rad over 2720 to 2834.
   `k1_cause.py` (ground truth only) lists the four segments of 00 where the two end on different frames: 2720/100,
   3260/700, 3500/800 and 3590/400. None lies in frames 0 to 1199, which is why the smoke run passed.
3. The devkit's err.txt also rounds each segment's rotational error to six decimals (two significant digits here);
   that alone moves the mean by about 1e-5, below the bound.

So the two programs compute the same metric and disagree on which frame ends four segments. Neither is wrong by its
own definition; the double-precision one is the one slamkit keeps. The bound of 1e-4 did not allow for a segment
boundary flipping, and a single flip on a sequence with small rotational errors is enough to exceed it.

Status: open. K1 stays FAIL in results.json. The same bound in chapter 02 (S3) can fail the same way on other
trajectories; reported to the coordinator, not changed here.

## L1 Penalty entry: an answerability rule that ignored the reference's own error (smoke run, open)

What failed: check L1, "the LIO's RMS tilt error is below the LiDAR-only one", on the synthetic IMU. Smoke run
(frames 0 to 1199): LIO 1.20 deg, LiDAR only 1.14 deg, so L1 FAIL.

Test that found the cause (frames 0 to 59, script in the scratch folder, then built into `validate.py` as post hoc
values): both the course odometry and KISS-ICP 1.3.0, two independent implementations, reach a tilt error of about
1 deg against the KITTI ground truth by frame 15 (course 0.96, KISS-ICP 0.99 deg; 1.02 and 1.05 deg without the
vertical correction). The road normal fitted in the raw scans changes by 0.27 to 0.36 deg between frame 0 and frames
5 to 15, while the ground-truth rotation predicts a change of 0.62 to 0.94 deg over the same frames. The scans and
two odometries agree with each other and disagree with the reference by about 1 deg in the first 1.5 s; the reference
cannot measure tilt below that. The synthetic IMU is built from the same reference, so it carries the same 1 deg, and
the filter, weighting about 1000 point residuals of 5 cm against it, follows the LiDAR.

Why this is a penalty entry: the answerability rule written before the run ("answerable if the LiDAR-only tilt error
reaches 0.1 deg at its 95th percentile") compared the effect with nothing but itself. It left out the reference error,
which the owner's rule requires. A one-minute check of the reference's vertical against the scans (the road-normal
test above) was possible before any LIO code was written.
Time spent on the LIO line before the stop: about 1.5 hours (derivation, `slamkit.lio` LIO code, tests, one smoke
run). Earliest point it was detectable: before the first line of LIO code. No commits.

Consequences: L1 stays as written and stays FAIL wherever it fails. The LIO line stops: no further LIO experiment or
tuning in this chapter. The post hoc values in `validate.py` (tilt at frame 15, tilt drift after frame 20, the road
normal test) are labelled post hoc and change no outcome. A new LIO question needs an answerability check reviewed
by someone else first. Also noted: because the synthetic IMU is built from the ground truth, any gain of the LIO in
RPE against that ground truth is partly the ground truth leaking through the IMU, not evidence for LIO.

Full run (all 4541 frames): L1 passed, LIO 1.07 deg against LiDAR only 1.31 deg. A check that fails on the first
1200 frames and passes on all of them, against a reference with a 1 deg error of its own, is not evidence either way;
the chapter reports both outcomes and calls L1 uninformative.

Status: open (cause found; the question is not answerable on this data).

## D1 Course odometry slipped sideways 37 to 41 frames after any start (development, fixed)

What failed: the scan-to-map loop written out by hand (numpy step or compiled step, `pose.inv_T` for the frame-to-frame
motion) drifted sideways by 0.1 to 1.8 m per frame from about frame 37 of KITTI 00, and from frame 137 when started at
frame 100. The exercise harness, which has the same loop, diverged on frames 100 to 159 in the same way.

Detectable: at the first 80-frame development run. Time spent before the cause was found: about 3 hours of runs.

Settings changed without effect, each run once (so none of these is evidence about the setting itself): centred
rotation update, planarity gate, KITTI vertical correction, newest point per voxel, 10 neighbours, a KISS-ICP-like map
(1 m voxels, 20 points), association threshold 1.5 m and 2.0 m, Geman-McClure scale 0.05, 0.7 and 1.0 m, 1.0 m
registration voxels, 0.25 m map voxels, point-to-point residuals, starting at frame 20.

Status: cause found (D3), fixed.

## D2 A wrong explanation, recorded as such

During D1 the working note said "tiny numeric differences decide whether a run slips". It was wrong. The differences
were not tiny: they were being doubled every frame (D3). The `slamkit.lio.Odometry` class, which inverts with
`np.linalg.inv`, never slipped; the note had put that down to chance.

## D3 Cause: the rotation left SO(3) and the error roughly doubled every frame (test found it, fixed)

Tests that found it:

1. Swapping halves with KISS-ICP 1.3.0 over frames 0 to 79: KISS-ICP's registration against the course map, worst
   one-frame error 0.059 m; the course registration against KISS-ICP's map, 0.064 m. Feeding course poses into
   KISS-ICP's map aborted the process inside Sophus, which asserts an orthonormal rotation. With the rotation projected
   back by SVD before that call, the swap ran.
2. At frame 37 of the failing run, the robust cost at the ground-truth pose was 25.7 against 33.4 where Gauss-Newton
   stopped, and the lateral cost profile around the truth was a clean bowl. The map was fine and the optimiser was
   being fed a distorted scan: the estimated rotation had $\max|RR^\top - I| = 0.025$.
3. The same loop, with `np.linalg.inv` in place of `pose.inv_T` for the frame-to-frame motion, did not slip.
4. Reproduction without data: random small updates through `apply_about` with the constant-velocity prediction
   $T_0 = T_{k-1}\,(T_{k-2}^{-1} T_{k-1})$ and the transpose as inverse. The deviation grew from 1e-16 to 3.3e-3 in 36
   steps (about 2.4 times per step) and to 0.47 by step 42.

Why: `pose.inv_T` returns $(R^\top, -R^\top t)$, the inverse only if $R$ is a rotation. If $R_{k-1} = Q(I + E)$ with
$E$ small and symmetric, the prediction $R_{k-1} R_{k-2}^\top R_{k-1}$ carries about $E_{k-1} + 2E_{k-2}$, so the
deviation obeys $e_k \approx e_{k-1} + 2e_{k-2}$ and grows like $2^k$. `apply_about` multiplies by an exact rotation
and so keeps whatever deviation it is given. A scan rotated by a matrix 1 % off orthonormal is sheared by about 12 cm
at 12 m, the distance of the street walls at frame 38.

Fix: `slamkit.lio.apply_about` projects $R$ to the nearest rotation (SVD) after every update.
Regression test: `tests/test_lio.py::test_apply_about_keeps_rotation_orthonormal_under_cv_chaining`.
After the fix, the hand-written loop ran frames 0 to 299, 100 to 399 and 400 to 699 with worst one-frame errors of
0.087, 0.126 and 0.094 m, and the swap of transpose and `np.linalg.inv` changed nothing.

Development data: frames 0 to 699 were used to find this, so the smoke frames (0 to 1199) are not held out. The
settings in `validate.py` were the ones in use before D1 and were not tuned after the fix.

Shared code: `slamkit.pose.inv_T` is used in other chapters. Any loop there that composes inverted estimates without
re-projecting can show the same growth; reported to the coordinator, not changed here.

### Chapter 27 (radar-events)

# Ledger, chapter 27

## 2026-12-17 R2 and R3 FAIL, open; E2 and E4 FAIL in the smoke run, closed by a library fix

All four failed in the first smoke run (KITTI 00 every 100th frame, EuRoC V2_01 0.6 s window). Work stopped until a
test had found each cause. No check or threshold was changed.

- E2 (every pixel keeps |L_last - L_first - C sum p| < C) and E4 (the interactive formula matches the generator within
  1 %): E2 gave 0.2000 = C at 672 pixels, E4 a 3.2 % difference, and the run printed a RuntimeWarning (invalid value
  in divide) from `events_from_frames`. Test: a script printed the intensity history of the failing pixels. All had
  returned to an earlier grey level (one went 81, 36, 81, 81), most in the linear segment below 20 DN where 4 DN is
  exactly C = 0.2. Such a pixel sits an exact multiple of C from its stored level, and floating-point rounding made
  `floor(|d| / C)` fire the last event one interval late, when L0 == L1, hence 0/0 and a level trailing by C. The unit
  test `test_events_fire_on_an_exact_tie` reproduced it before the fix. Fix in `slamkit.exotic.events_from_frames`:
  `floor(|d| / C + 1e-9)` and a guard on the division. E2 and E4 pass with the checks unchanged. Closed.
- R2 (median 3D velocity error below 0.05 m/s, and plain least squares at least 5 times worse): smoke 0.0655 m/s,
  full run 0.0633 m/s (907 frames; plain least squares 3.733 m/s). Test: the same scans with the simulation's parts switched off one at a time
  (a scratch script, five draws on each smoke frame; its deciding part, the clean and angle-only reruns, is kept
  as the post hoc block in `validate.py`, check P3 and the value `ez_ang_ms`). With no moving objects and no ghosts the predicted vertical standard
  deviation is still 0.068 m/s and the measured one 0.070 m/s, because the returns' elevations are bunched near the
  horizon. The 0.05 m/s bound was a guess below what the geometry allows; evaluating `doppler_cov` on one scan before
  writing it would have shown that. Open.
- R3 (mean normalised squared error in [2.6, 3.4]): smoke 6.09 over 900 draws, full run 6.89 over 18140 draws. Test: the same
  ablation. Without the injected moving objects and ghosts the mean is 2.93 (post hoc check P3: 3.17 over 4535 draws in the
  full run), so the covariance model is right for the returns it describes. The excess comes from moving-object returns
  whose own radial speed falls inside the 0.5 m/s RANSAC gate; they enter the consensus set in clusters. A second,
  smaller effect: with angle noise only (no Doppler noise, no movers) the vertical velocity is biased by about
  -0.027 m/s, the errors-in-variables bias of least squares with noisy rays, which the first-order covariance omits.
  Open.
- Not a failure, recorded because it changed between runs: R5 passed in both, but the smoke run's 45 frames gave a
  lever arm of -0.08 +- 0.18 m (one outlier in the ground-truth lateral velocity dominated), the full run's 907 frames
  0.60 +- 0.03 m. A lever arm fitted from few turns is not a lever arm.
- Open: R2 and R3 stay failed as written. The owner may waive them and accept P3 and the ablation, or ask for new
  criteria.
- Cost: about 40 minutes. Detectable before the run: R2 yes, by evaluating eq-doppler-cov on the scan geometry; R3 in
  part, by asking what a 0.5 m/s gate lets through.

### Chapter 28 (maps-for-purpose)

# Chapter 28 ledger

One entry per failed check. Status stays open until the course owner closes it.

## M1: injected heading error, control above its bound

- Found: first smoke run, 2026-12-17 (stride 20). Control (no injected error) 0.604 m RMS at 30 m against a bound of
  0.10 m; with 1.0 deg injected, 0.637 m against 0.524 +- 0.10 m. Recovered yaw: control +0.434 deg, injected
  -0.565 deg, so the injection itself was recovered to 0.001 deg
- Test that found the cause: raw Velodyne scan pairs across the two passes (nearest frames, 9 pairs from 2347/3285 to
  2453/3405), each placed with its ground-truth pose and registered with Open3D point-to-plane ICP (0.2 m downsampling,
  0.5 m correspondence distance), using no chapter code. The ground truth needs corrections that grow along the pass:
  across the street from -0.14 to +0.77 m, along it up to -1.26 m, vertically up to +0.34 m; yaw within 0.2 deg.
  Consecutive scans inside one pass need under 0.02 deg. Speeds on the two passes match where the offset is largest
  (9.4 and 9.4 m/s at 2386/3330, 0.63 m across), so a clock offset between scans and poses does not explain it
- Cause: the check assumed the KITTI ground truth agrees with itself at the revisit to well under 0.1 m. It does not:
  the two passes are up to about 1 m apart, and a rigid fit absorbs the growing offset as a 0.43 deg rotation. The
  bound was set on a false premise about the reference, not on the apparatus
- Effect on the chapter: the "ground-truth map" is a reference with about 1 m of internal inconsistency at the
  revisit; double-wall offsets below that floor cannot be measured on this street
- Hours: about 0.5 h. Detectable at: the first smoke run (no commits)
- Status: open

## M2: double-wall offset of the dead-reckoning map

- Found: first smoke run, 2026-12-17. Dead reckoning: measured 1.197 m, predicted 7.115 m. LiDAR odometry in the same
  check: measured 4.635 m, predicted 4.515 m, within its bound
- Test that found the cause: the same pass maps registered with the correspondence distance staged from 12 m down
  (12, 6, 3, 1, 0.4 m) instead of from 3 m: 6.912 m (stride 20) and 6.918 m (stride 5), against 7.115 m predicted
- Cause: the measurement's ICP started at a 3 m correspondence distance, smaller than the 7 m offset it had to
  measure, and converged to a local minimum. The check's procedure, not the prediction, was wrong
- Status: open. A post hoc record with the wider capture range is in `validate.py` (P2), labelled as such

## T0 (post hoc): the ORB-SLAM3 result file

- Found: inspecting `v1/results/orb_slam3_kitti_00/result.json` before building anything from it (2026-12-17)
- Test: 4480 poses whose rotations are all exactly the identity; translation steps of a constant 3.3 mm in x; a path
  of 14.9 m against 3724 m for KITTI 00; `execution_time_seconds` 0.0. It is a placeholder written by a stub, not an
  ORB-SLAM3 run
- Effect: the chapter uses LiDAR odometry (Open3D ICP) as its estimated trajectory instead
- Status: open

## Self-correction (not a check): the cause of the low LiDAR-odometry IoU

- Claim I drafted into the chapter before testing it: the odometry map scores far below dead reckoning at a similar
  ATE because of tilt (1.71 deg RMS against 0.04 deg)
- Test: rebuild the odometry map with the ground truth's roll and pitch. IoU 0.103 -> 0.107; the claim was wrong
- Second test: also give it the true height (vertical RMS error 1.63 m against 0.05 m for dead reckoning). IoU 0.300,
  Chamfer 0.333 m, in line with dead reckoning (0.295, 0.400 m). The chapter text states this result
- Both are diagnostics in `validate.py`, not pass/fail checks

### Chapter 33 (certificates)

## Chapter 33: initialisation, global optimality and certificates

### Smoke run 1 crashed in the toy's certificate (2026-12-17)

- What failed: `certify.min_eigenvalue` raised ARPACK error -9999 ("could not build an Arnoldi factorization") on the
  3-pose toy, before any check was evaluated
- Test that found the cause: `scratchpad/ch33-fail/t_arpack.py`. The pencil (S_g, B) of the toy is 8 x 8 and B has
  rank d n = 6; ARPACK's default Krylov size is min(8, max(2k + 1, 20)) = 8, more vectors than the 6-dimensional
  B-inner-product space holds. With ncv = 6 the same call returns the four smallest eigenvalues, equal to dense
  LAPACK on the formed reduced matrix (-62.11, -13.07, 1.79, 26.56)
- Fix: `min_eigenvalue` caps ncv at d n. No check or threshold changed
- Status: fixed (a crash of the instrument, not a failed check)

### H1 fails: the certified optimum is not efficient at intel's noise (smoke run 2, 2026-12-17)

- What failed: the mean NEES per degree of freedom of intel's farthest pose over 200 Monte Carlo optima was 1.82,
  against the band [0.86, 1.15] of an efficient estimator. The translation part carries it (2.08 per dof; heading
  1.12)
- Test that found the cause: `scratchpad/ch33-fail/t_h1.py` reruns the same Monte Carlo with kappa and tau multiplied
  by s (noise sigma divided by sqrt(s)) and the CRLB recomputed for the same s. NEES per dof: 1.82 at s = 1, 1.07 at
  s = 100, 0.91 at s = 10^4; over all poses jointly 1.04, 1.00, 1.00. The harness (Fisher information, tangent
  frames, noise model) gives an efficient answer once the noise is small, so the excess at s = 1 belongs to the
  estimator. `scratchpad/ch33-fail/t_h1b.py` certified the six draws with the largest NEES (27 to 55) and six
  typical ones: all twelve are certified global optima (lam_min >= -8e-13), so the heavy tail is not wrong local
  minima. The median NEES is 2.86 against 2.37 for chi2(3): the whole distribution is wider, not only its tail
- Cause: at intel's own noise (rotation sigma 3.3 deg per edge at the median, 4.2 deg at most) the farthest pose,
  25.5 m from pose 0, has a CRLB of 16 deg in heading and 5.9 m in position. Heading errors that large enter its
  position through a map far from linear, and the maximum-likelihood estimate is efficient only in the
  small-noise limit [@carlone2026handbook, pdf pp. 190 to 191]. H1's expectation, efficiency at the real noise level,
  was wrong
- Post hoc: H1b repeats H1 with the noise sigma divided by 10
- Status: open (H1 stays failed until the course owner decides)

### K2 fails: two staircases stopped at a rank cap (smoke run 2, 2026-12-17)

- What failed: at 20 deg, 2 of 10 staircases ended without a passing certificate, both at rank 6
- Test that found the cause: `scratchpad/ch33-fail/t_k.py` reran the ten 20-deg instances with the cap on the
  staircase's rank raised from d + 3 = 6 to 12. All ten end certified, at ranks 5 (one), 6 (seven) and 7 (two). The
  two failures were the cap in `certify.staircase`, a limit of the instrument that Algorithm 1
  [@rosen2019sesync, pdf p. 16] does not have, not a failure of the relaxation or the certificate
- Fix: `staircase` has no cap below d n + 1. K2 and its threshold are unchanged
- Status: fixed in the instrument; K2 is re-evaluated by the full run

### K1 fails: the rounded estimate's gap at 20 deg is ten times SE-Sync's (smoke run 2, 2026-12-17)

- What failed: the mean relative gap (F(R^) - p_SDP) / p_SDP of the rounded, unrefined estimate at 20 deg was 1.4e-1
  against the band [2e-3, 5e-2] around the value read off SE-Sync's Fig. 2a (9.8e-3, pdf p. 22). At 8 deg it passed
  (3.4e-7 <= 1e-4)
- Tests:
  - `scratchpad/ch33-fail/t_k.py`, per instance at 20 deg: every p_SDP is certified (Theorem 7, so it is the
    relaxation's optimum, not a solver's guess); the unrefined gaps run from 4.4e-2 to 4.8e-1 (median 9.3e-2), so the
    mean is not one outlier; the fourth singular value of the relaxation's solution is 10 to 15 against 29 to 31 for
    the first three, a solution far from rank 3. The same rounded estimate refined by Newton has a mean gap of 1.4e-2
  - `scratchpad/ch33-fail/t_k_unique.py`: on two instances the staircase from the chordal answer at rank 3 and from a
    random point at rank 5 (SE-Sync's r0) reach the same Z = Y^T Y to 1e-11 and the same rounded cost. The optimum is
    unique, so the rounded gap is a property of the data, not of the solver's path
  - SE-Sync's own `round_solution.m` and `SE_Sync.m` (GitHub master, read; sha256 e98ba20c..., 51bae677...) do what
    `certify.round_solution` does and report the rounded estimate without refinement, as K1 assumed. The noise model
    is the same as the paper's Algorithm 4 (pdf p. 27): angle from vM(0, 2 kappa) about a uniform axis
- What is left: the instrument reproduces SE-Sync's definition on a certified, unique optimum. The difference must
  come from the data or from SE-Sync's solver tolerances: the paper does not define "nearby" for loop closures
  (pdf p. 20) and no generator is published, and SE-Sync stops its local search at a gradient norm of 1e-2 or a
  relative decrease of 1e-5 and accepts lam_min > -1e-4 (`SE_Sync.m` defaults), so its Y* need not be the exact
  optimum
  - `scratchpad/ch33-fail/t_k_density.py` tests the first: the same pipeline at 20 deg with loop-closure candidates
    among all 26 lattice neighbours instead of the 6 face neighbours (p_LC = 0.1 in both; 1944 edges against 1172 on
    average, five realizations each). The mean rounded gap falls from 1.75e-1 to 3.8e-4 and the rank of the relaxation's
    solution from 5 or 6 to 3 or 4. SE-Sync's 9.8e-3 lies between the two. K1's expected value depends on a detail the paper does
    not give by more than two orders of magnitude, far more than the check's factor-of-5 band
- Cause: K1 compared against a curve whose scenario cannot be reproduced from the paper; the gap at 20 deg is set
  mostly by how many loop closures the cube has. The instrument is not implicated. SE-Sync's solver tolerances are
  not tested and remain a second possible contribution
- Post hoc: K1b applies K1's bands to the rounded estimate refined by Newton
- Status: open (K1 stays failed until the course owner decides)

### G1 fails on sphere2500: GTSAM's chordal relaxation is anchored softly (full run, 2026-12-17)

- What failed: GTSAM's `InitializePose3.computeOrientationsChordal` and `certify.chordal_rotations`, given the same
  weights, differ by up to 4.3e-3 rad on sphere2500 against a threshold of 1e-8; parking-garage passed at 9.8e-9
- Test that found the cause: `scratchpad/ch33-fail/t_g1.py`. GTSAM's `buildLinearOrientationGraph`
  (`InitializePose3.cpp`, lines 38 to 71, read at 4.3.2) ties pose 0 to an extra anchor key, and the anchor to the
  identity by a prior of precision 1 written into the code; slamkit holds R_0 = I exactly. A numpy replica of
  GTSAM's soft-anchored system equals GTSAM's output to 7e-15 rad on sphere2500 (3e-13 on garage), so the replica is
  GTSAM's system and the 4.2 wheel behaves as the 4.3.2 source reads. The same replica with both anchor weights set
  to 1e10 equals `chordal_rotations` to 5e-11 rad (5e-14 on garage). A stiffer prior on pose 0 alone (sigma 1e-6)
  does not help (4.3e-3), because the anchor's own prior stays at precision 1
- Mechanism: the relaxed problem is homogeneous and decouples by rows, so its solution with R_0 = B is B times the
  solution with R_0 = I. A soft anchor makes B a general matrix, set by how inconsistent the graph is (SE-Sync's cost is
  1687 on sphere2500 and 1.26 on garage), and the projection onto SO(3) of B R_i is not that of R_i. The two
  estimators differ; neither implementation is wrong
- Status: open (G1 stays failed until the course owner decides)

### Chapter 35 (reproducing-a-paper)

# Chapter 35 ledger

One entry per failed check or false premise, newest last. Only the owner closes an open entry.

## 1. 2026-12-17 the brief's premise: "a built ORB-SLAM3" and "an earlier KITTI 00 run" (open, for the owner)

- `v1/orb_slam3_official/ORB_SLAM3` is commit 4452a3c with a clean `git status`, but `lib/` is empty and no example
  binary exists (`find / -name stereo_inertial_euroc` lists only modified copies under `~/project/ros`). Its
  `build/CMakeCache.txt` (10 Nov 2025) shows a configure step that never produced a library.
- Test that found why: the authors' own `build.sh`, run unchanged on a copy, stops with
  `sigslot/signal.hpp: 'decay_t' is not a member of 'std'`: Pangolin 0.9.3 needs C++14, the CMakeLists forces C++11.
- `v1/results/orb_slam3_kitti_00/result.json` is not an ORB-SLAM3 output. Test: all 4,480 rotations are exactly the
  identity, every step is +3.3 mm in x (one distinct value), the path ends 14.8 m from the start on a 3.7 km
  sequence, and `execution_time_seconds` is 0.0. It was not used.
- Cost: about 40 minutes of building. Detectable before any work: yes, with `ls lib/` and one look at the json.

## 2. 2026-12-17 build attempts 2 and 3 and the first smoke run: every run aborted (closed by a build change)

- Attempt 2 (C++17): `src/LoopClosing.cc` applies `++` to a `bool` at lines 985, 1236 and 1809; C++17 forbids it.
- Attempt 3 (ORB_SLAM3 as C++14, third-party code left to its own CMake): built, and all 10 smoke runs exited with
  SIGABRT, "double free or corruption (out)", at the first map. Smoke FAIL; work stopped.
- Test that found the cause: a gdb backtrace puts the free in `g2o::HyperGraph::clear()`, called from
  `Optimizer::PoseOptimization`. `flags.make` shows g2o compiled with no `-std` flag, so g++ 11 used its default
  gnu++17, while libORB_SLAM3 was gnu++14. Eigen's aligned `operator new` differs between the two standards, so an
  edge allocated in one library was freed by the other. The authors' Ubuntu 18.04 (g++ 7, default gnu++14) never
  mixed them.
- Change: every part built as C++14 (`$SLAM_EXTRA/orbslam3_runs/src/build_ch35.sh`). No source file changed. The
  failed runs are kept in `si_smoke_failed_build3/`. Smoke rerun: all 10 runs exit 0.
- Cost: about 20 minutes. Detectable before the run: yes, by comparing `-std` across the `flags.make` files.

## 3. 2026-12-17 smoke check RS: FAIL, open

- Criterion (written before the first run): in the smoke run no run may fail, a failed run being one whose file
  pairs with ground truth for fewer than 90 % of the frames inside the ground-truth span.
- Result: all 10 runs "failed" with 514 of 575 frames, 89.4 %.
- Test that found the cause: in every run the file starts exactly at given frame 86 and is contiguous after it, and
  the log holds 86 lines "not enough acceleration" or "not IMU meas". The stereo-inertial initialisation
  (`Tracking.cc` line 2347) waits until the mean acceleration changes by 0.5 m/s² between frames; the vehicle sits
  still for 4.3 s, 61 of those frames have ground truth, and on a 30 s prefix that is 10.6 % of the frames. On the
  full sequence the same wait is under 3 %. Post hoc check P-RS records this and passes.
- Not done: the 90 % rule was not changed, for the smoke or the full run.
- Open: the owner may waive RS for the smoke run.
- Cost: 10 minutes. Detectable before the run: yes, from the 1.2 s gap between the first image and the first
  ground-truth sample plus any start-up wait, had I measured the wait first.

## 4. 2026-12-17 a finding from the smoke run, recorded as post hoc check P-YAW (no failed check)

- The smoke output showed a 4-DoF (yaw) aligned ATE of about 1.5 m against 15 mm with SE(3). Test: the first pose
  in `f_traj.txt` is the identity, and the tilt of the SE(3) alignment rotation (107.1 deg) equals the ground-truth
  body tilt at that frame (106.6 deg). `SaveTrajectoryEuRoC` writes poses relative to the first keyframe's IMU body
  frame, so the file has lost the gravity direction the estimator had. `kf_traj.txt` keeps the gravity-aligned world
  and its yaw alignment works (26 mm). Chapter 02's advice (4-DoF for visual-inertial) needs the file's frame to be
  gravity-aligned; this file is not.

## 5. 2026-12-17 smoke check RS for monocular-inertial: FAIL, open

- Criterion (added before any monocular-inertial run): the 5 smoke runs on the first 600 frames of V2_01 pass RS
  with the same bounds as stereo-inertial.
- Result: all 5 runs "failed" the 90 % coverage rule with 499 of 575 frames.
- Test that found the cause: every file starts at given frame 101 (5.05 s, when monocular initialisation succeeds
  after the vehicle starts moving) and is contiguous to the last frame. Same mechanism as entry 3, through a
  different initialiser, which logs nothing while it waits. Post hoc check P-RS for mi records it. I wrote this
  criterion after seeing entry 3 and should have predicted the failure from it.
- Open: the owner may waive RS for the monocular-inertial smoke run.

## 6. 2026-12-17 post hoc check P-YAW: FAIL in the full run, open

- Criterion (written after the smoke run, so post hoc): for the median si run of each sequence, the tilt of the
  SE(3) alignment rotation matches the ground-truth body tilt within 2 deg, and the first pose of the file equals the
  identity to 1e-6.
- Result: tilts agree within 0.7 deg on all three sequences; the first pose differs from the identity by 4e-6 on
  V2_03 (8e-8 and 3e-7 on V2_01 and V2_02).
- Test that found the cause: the first rows of ten files hold translations and quaternion parts between 1e-9 and
  1.6e-6. ORB-SLAM3 composes the saved pose from single-precision `Sophus::SE3f` products (float epsilon 1.2e-7), so
  a few float round-offs on metre-sized terms give exactly this size. My 1e-6 bound was not derived from the float
  type; the finding (the file is in the first body frame) stands.
- Not done: the bound was not changed.

## 7. 2026-12-17 R-si_v203: FAIL, open

- Criterion (pre-registered): Table II's 24 mm lies inside the range of our 10 runs, and our median is within a
  factor 1.5 of it.
- Result: range 18.8 to 258.6 mm contains 24 mm; median 37.1 mm, ratio 1.55. Not reproduced.
- Tests so far: every run kept one map and accepted exactly one loop; the two worst runs (258.6 and 97.8 mm) have
  their largest error (558 and 228 mm) about 5 s after the first estimate, so their excess comes from the
  initialisation; removing them would still leave a median near 35 mm, so the initialisation does not explain the
  median. Diagnostic D1 (5 more runs, one at a time, rule written before they ran): median 22.6 mm (19.1, 36.9,
  26.5, 20.8, 22.6), below the 36 mm line. This points at machine load (1-minute load average median 24, max 67 on
  32 threads, shared with other agents) but does not settle it: a one-sided rank test against the 10 parallel runs,
  chosen after seeing D1, gives p = 0.08. The pre-registered verdict on the 10 runs stays FAIL. Untested causes: the
  code version (V1.0 against the paper's earlier code), the second timestamp file `V203_2.txt` in the repository
  (starts later; nothing says which file the paper used), and the machine itself.

## 8. 2026-12-17 G2 (left-camera ground truth equals the authors'): FAIL, open

- Criterion (written before the stereo runs were scored): positions within 1 mm and rotations within 0.1 deg of the
  repository's `evaluation/Ground_truth/EuRoC_left_cam/V20x_GT.txt` at shared timestamps.
- Result: positions agree to 0.2 micrometres at 5,809 timestamps; rotations differ by up to 179 deg.
- Test that found the cause: compared against four candidates in two quaternion orders, the file's quaternion
  (read w first, as its header says) equals the transpose of R_RC to 0.000 deg: the file pairs the camera position in
  the world with the world-to-camera rotation. ATE uses positions only, so the authors' ATE is unaffected; any
  rotation metric (RPE, evo's full-pose APE) computed with this file is wrong. Our stereo scoring does not use it.
- Not done: the criterion was not changed.

## 9. 2026-12-17 F1 (file accounting) and E1 (slamkit equals evo): FAIL, open

- F1 failed on 10 of 60 files, all stereo (V2_01 and V2_03): timestamps not strictly increasing.
- Test that found the cause: the repeated rows are exact copies of the previous row (same time, same pose), and they
  begin where the log reports "Fail to track local map". `Tracking.cc` lines 2313 to 2317 push the last pose and
  the last timestamp again for a frame that was not tracked, and mark it lost only if the state is LOST, not
  RECENTLY_LOST, so `SaveTrajectoryEuRoC` writes it.
- E1 failed by up to 61 mm with unequal pair counts, on the same stereo files. Test: with the repeated rows removed,
  evo equals slamkit exactly on all 15 stereo runs, pairs included. slamkit pairs each ground-truth sample once and
  keeps the first copy; evo pairs every copy. The authors' script reads the file into a dictionary keyed by time, so
  it also keeps one. This test now runs inside `validate.py` (value `e1_dedup_max_diff_m`: 7e-16 m, pairs equal).
- Not done: neither check was changed; the stereo ATE in the chapter is slamkit's, which matches the authors' rule.

## 10. 2026-12-17 R-mi_v201, R-st_v202, R-st_v203: FAIL, open

- mi V2_01: median 51.1 mm against 42 (ratio 1.22, inside the factor), but 42 lies below all 5 runs. Cause not
  tested.
- st V2_02: median 63.6 mm against 28, ratio 2.27, every run above the paper. Cause not tested.
- st V2_03: all 5 runs fail the 90 % coverage rule (85 % or less; up to 3 maps; tracking lost and new maps started,
  as the paper says happens on this sequence, pdf p. 11). The ATE of the frames that are in the files ranges from
  341 to 1008 mm and contains the paper's 521 mm, which suggests Table II also scored a partial trajectory there.
- mi V2_02 run 4 also failed the coverage rule (first output at 14.2 s instead of 4.6 s: the first map was
  discarded, "Frames set to lost", and initialisation restarted); the verdict for that sequence still passes.
<!-- end of chapter ledgers -->
