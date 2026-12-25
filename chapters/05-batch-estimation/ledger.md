# Ledger, chapter 05

The first smoke run (2026-12-17, 6.5 min, first 2500 KITTI 00 frames) failed D1, G1, G2, V3, R1, R2 and R3, and raised
`RuntimeWarning: divide by zero encountered in log` at the R3 slope fit. Work stopped until a test found each cause.
The tests are in the scratch folder `ch05-tests` (t_gtsam.py, t_robust.py, t_more.py, t_mu0.py, t_huber.py, t_r2.py,
t_r2b.py); their findings are copied here.

## 2026-12-17 Bug in slamfoundry.opt: LM's starting damping was scaled twice (D1, R3, the log warning), open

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

- Results: positions 5.7e-5 m apart (criterion 1e-6), costs 11.961113927 (slamfoundry) and 11.961114224 (GTSAM);
  marginals 7.7e-5 apart (criterion 1e-6).
- Test (t_gtsam.py, now `test_exact_false_equals_gtsam_between_jacobian`): GTSAM's linearised factor equals (-Ad, I)
  to machine precision, while the exact Jacobian is (-Jr^-1(r) Ad, Jr^-1(r)); the two differ by 0.15 for a residual of
  0.3 m and 0.2 rad. t_r2.py: GTSAM's Marginals equal the inverse of slamfoundry's Hessian built with GTSAM's Jacobian
  to 9.5e-12. t_r2b.py: GTSAM's LM stops after 4 iterations with lambda at its bound, where the exact gradient is
  1.7e-2; slamfoundry's exact LM from there moves 5.7e-5 m and lowers the cost to its own value.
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

- Result: GTSAM against slamfoundry, Huber 6.7 m, Cauchy 1.9e-2 m, Geman-McClure 3.2e-3 m (criterion 1e-5 m).
- Test (t_r2.py): with Jr^-1 replaced by I in slamfoundry, Cauchy matches GTSAM to 2.3e-10 m and Geman-McClure to
  4.2e-6 m. Huber stays 4.8 m apart, so t_r2b.py: at GTSAM's Huber answer the exact gradient is 6.1e2 and the cost
  2917.35; slamfoundry's exact LM from there reaches cost 2888.61, the same as from dead reckoning. GTSAM's approximate
  direction stops being a descent direction near the false closure's large residual (u = 913, Jr^-1 far from I).
  Raising GTSAM's lambda bound from 1e5 to 1e12 does not change it (t_more.py).
- What changed: post hoc check R2b (slamfoundry from GTSAM's answer reaches slamfoundry's answer). R2 stays failed.
- Cost: 30 minutes. Detectable before the run: partly, by the G1 factor test above.

## 2026-12-17 R3: Huber's IRLS was still moving at the 300-iteration cap, open

- Result: slopes L2 +1.01, Huber +0.19 (criterion 0 +- 0.15), Cauchy -1.02, Geman-McClure nan (the mu_0 bug above).
- Test (t_huber.py, m = 5 m, after the mu_0 fix): every step is accepted, the false closure's u falls 43.2, 42.0,
  41.5, 41.3 per 100 iterations and the largest position step per 100 iterations falls 0.64, 0.15, 0.060, 0.023,
  0.008 m: linear convergence with a ratio of about 0.99 per iteration, so 300 iterations leave the shift about 0.1 m
  short. The loop pair is 205 keyframes apart, so the rest of the graph holds it weakly against the outlier's
  stiffness k/u.
- What changed: the R3 solves get 5000 iterations and report whether every one converged; the criterion and its bands
  are unchanged. This is a harness change made after a failure; R3's first result stays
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
  slamfoundry/opt.py, during R3 (whose solves now get 5000 iterations).
- Test (t_warn.py, R3 Huber at m = 5 m on the smoke graph, warnings raised as errors): every step is accepted, so
  Nielsen's rule divides mu by 3 each time; mu is exactly 0 from iteration 671, a later rejected step multiplies 0 by
  nu until nu overflows to inf, and 0 * inf = nan. The solve stopped after 1002 iterations, not converged.
- Fix: mu is floored at 1e-20 mu_0 after every accepted step. No check changed. The warning test is rerun on the
  fixed code, and the smoke run again.
- Cost: 15 minutes. Detectable before the run: yes; the R3 trace in t_huber.py already showed mu at 1.9e-51.

## 2026-12-17 G1b (post hoc) fails in the full run by slamfoundry's own stopping accuracy, open

- Criterion (post hoc, written before it was run): exact gradient at GTSAM's answer above 1e-6, GTSAM's cost above
  slamfoundry's, and slamfoundry LM started from GTSAM's answer within 1e-6 m of slamfoundry's answer.
- Result (full run, 455 keyframes): gradient 2.1e-2 and costs 28.511033651 (GTSAM) against 28.511031595 hold;
  the end points are 1.3e-6 m apart. Smoke: 5.6e-8 m, pass.
- Test (t_g1b.py, t_g1b2.py): slamfoundry LM from dead reckoning stops after 13 iterations with an exact gradient of
  3.4e-6; from GTSAM's answer it stops with 8.1e-10. Three Gauss-Newton steps from each bring both to 6e-10 and to
  7.4e-13 m of each other, moving the first by 1.4e-6 m. The step LM could not take predicts a cost decrease of
  9.8e-14 on a cost of 28.5, a few units of rounding: the gain-ratio test cannot tell it from zero, rejects it, raises
  mu and stops. My 1e-6 m threshold was finer than an LM run on this cost can resolve.
- What changed: nothing. G1b stays failed as written; the explanation of G1 (GTSAM stops where the exact gradient is
  2.1e-2) is not affected.
- Cost: 15 minutes. Detectable before the run: yes, by comparing the predicted decrease of the last step with the
  rounding of the cost.

## 2026-12-20 decision: G1, G2, R2 findings; D1 and G1b retired and replaced; R1 open with a harness fix

- G1, G2, R2 ruled findings about GTSAM 4.2: BetweenFactorPose3's Jacobian is (-Ad, I) without Jr^-1(r)
  (BetweenFactor.h:112-119); G2b reproduces GTSAM's Marginals to 1.2e-11 with that approximation; R2b shows slamfoundry's
  exact LM from GTSAM's robust answers reaches its own.
- D1r (replaces D1), written before it ran: Madsen et al. Algorithm 3.16 written out in validate.py, D = I, mu_0 =
  1e-3 max a_ii, with update (2.21) Nielsen or (2.20) Marquardt; curve redrawn with noise seed 2, 40 x 40 starts half a
  cell off D1's grid; Nielsen must converge from at least as many starts with a median iteration count not larger.
  Full: both converge from all 1600; medians 21 (Nielsen) and 24 (2.20). PASS (smoke identical: the curve is not cut).
- G1br (replaces G1b), written before it ran: graph redrawn with noise seed 1; exact gradient at GTSAM's answer above
  1e-5, GTSAM's cost above slamfoundry's by more than 1e-12 relative, slamfoundry LM from GTSAM's answer ends with gradient
  below 1e-5 and cost within 1e-12 relative of slamfoundry's. Full: gradient 2.1e-2 at GTSAM's answer and 9.4e-8 after;
  costs 15.771551808 (GTSAM), 15.771550882108 (slamfoundry, both starts), relative 2.2e-14. PASS (smoke: 3.2e-3, 6.2e-8,
  9.6e-14, PASS).
- R1 (stays open, D): harness fix. The false-pair selection took keyframe N/2 = 227 and the earlier keyframe nearest
  to 50 m, which was 126.2 m away (no keyframe 50 or more earlier comes closer). Now the first keyframe from N/2 on
  with a partner within 1 m of 50 m: pair 35-238, 50.0 m. Effect on the full run: L2 44.69 -> 40.55 m, Huber 3.61 ->
  3.64, Cauchy 2.83 -> 2.82, Geman-McClure 11.087 -> 11.087 m (clean L2 2.865 m); R1 still fails on Geman-McClure.
  R2's numbers moved with the new pair (Huber 7.0 -> 2.3 m). Smoke: pair 54-133, 49.6 m (was 89.1 m).
- Smoke-run note: S2 failed in the smoke run (sparse exponent 1.63 > 1.5) under a machine load average of several
  hundred from other chapters' runs (CONTRIBUTING.md rule 9: wall-clock slopes measure the load); it passed in the full run
  (1.12). Not investigated further; no code on its path changed. R3 failed in the smoke run as recorded above
  (smoke graph only) and passed in the full run.

- 2026-12-21, idle re-timing (load 1.8 at start, 3.7 at end, 32 cores): S2 passes, dense exponent 2.89, sparse 1.07,
  976x at n = 13620. With the same code, the smoke failure of 2026-12-20 (sparse exponent 1.63 at load in the hundreds)
  did not recur on an idle machine, which supports load as its cause. No other outcome changed.

## 2026-12-22 chapter review: two sentences corrected

1. Gao's eq. 5.34. The chapter said the ratio is "negative for a good step". Numerator and denominator are both changes,
   not decreases, so a good step gives a positive ratio. The real difference from @eq-gain is the denominator: g^T d
   leaves out the quadratic term, and for a full Gauss-Newton step on a quadratic cost
   (g^T d + d^T H d / 2) / g^T d = 1/2.
2. GTSAM 4.2's between factor. The chapter said the library omits the inverse right Jacobian. The header at tag 4.2
   (lines 112 to 119) has it behind GTSAM_SLOW_BUT_CORRECT_BETWEENFACTOR, off by default; chapter 13 already said so. The
   measured results stand: they are about the default build that `pip install` gives.

## 2026-12-22 a bias common to the run: check V5 (review 05, item 1)

- Confirmed: V1, V2 and the chi-square test draw the noise the solver assumes. With the same standard deviations and 5 % of the
  odometry variance common to the run the reported covariance is far too small, and no check covered it.
- V5 added with its criteria in the docstring before its first run (sandwich covariance at the truth against 1000 solves: ratios,
  coverage, mean cost). At 50 % the values are reported and not checked. The first run was the smoke below.
- Smoke (250 keyframes, 2 closures): f = 0 is a control, coverage 0.959 and 0.953, both flags 6 %. f = 0.05: coverage 0.591
  and 0.676 against 0.602 and 0.696 predicted, variance ratios 0.945 to 1.106, twice the cost 26.7 against 27.0 predicted, PASS.
- Prediction for the full run, written before it: V5 passes; coverage at the less certain keyframe between 0.5 and 0.85 (the
  review's own graph gave 0.80), twice the cost near 60 for 36 degrees of freedom, the sum of the residuals flags more runs
  than the cost; every existing value unchanged except timings.
- Full run (2026-12-23, 455 keyframes, 6 closures): V5 PASS, coverage 0.655 and 0.864 against 0.638 and 0.842 predicted, ratios 0.915 to
  1.025, twice the cost 70.2 against 66.6 (inside its 3 standard errors), flagged by the cost in 62 % and by the sum in 79 % of the runs. At 50 %:
  coverage 0.112 and 0.197, twice the cost 368 against 342, unchecked. The control f = 0: 0.953 and 0.948, 36.4 for 36. No existing
  verdict or value changed except timings. `exercise.py --reference`: all agree.
- Timings: the machine was shared with other jobs. In that run (load above 100) the dense solve took 238 s against 14.6 s before; the full
  run was repeated at a load of about 45 and every other value came out the same. `results.json` holds the second run as it was written:
  dense 92.9 s, sparse 168.6 ms, ratio 551 (before: 14.56 s, 14.9 ms, 976). These timings, and only these, describe the load and not
  the solver. Open: rerun `validate.py` on an idle machine.

## 2026-12-23 full run on an idle machine

The dense solve takes 14.4 s (92.9 on the loaded machine), the sparse one 11.6 ms, speed-up 1239 (551). Only timings changed.

## 2026-12-24 Figures redrawn, and one statement of the text corrected (no recorded value changed)

- The text said that Gauss-Newton fails on Gao's curve where the exponential is either huge or flat. All 405 failing starts are flat
  ones. None of the 669 starts whose largest exponent is above 6 fails. A second implementation with three free parameters and other noise
  agrees: 0 of 670 steep starts fail, 473 of 1011 others do.
- `pose-graph.png`, right panel: the single timings were never stored, so the redrawn points were read from the earlier figure. They
  reproduce the recorded slopes (2.85 and 1.05), and the recorded times at 13,620 unknowns within 1 %. The next full run replaces them.
