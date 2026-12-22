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

## 2026-12-20 Owner's ruling: R2 retired and replaced by R2r; R3 stays open

The owner ruled on 2026-12-20 (`decisions.json`): R2 could not pass as written and is retired; R3 (slow movers pass
the RANSAC gate) is a limit of the method and stays open.

R2r, written in `validate.py` before its first run: on held-out frames 3 + 5n of KITTI 00 and noise seeds
[k, 20261220], the median |v_rs - v_gt| must be at most the 99th percentile of 2000 Monte Carlo medians drawn from each
frame's eq-doppler-cov covariance. Rule-8 self-tests: errors drawn from the model pass, the same scaled by 1.5 fail.

- First smoke run: stopped on the rule-8 assert (1.5 x the model passed). Test (scratch script, model errors at the
  chapter's median standard deviations): with 45 frames the 99th percentile of the median is 1.41 x its centre, and a
  1.5 x control passes 32 % of the time; with 907 frames, 1.07 x and never. Cause: the smoke had cut the frames, which
  are the samples of the statistic. Fix before any R2r result: R2r uses the same 908 frames in smoke and full run. No
  bound changed.
- Second smoke run and full run (identical): median 0.0607 m/s over 908 frames, model median 0.0544 m/s, 99th
  percentile 0.0587 m/s. R2r FAIL.
- Test that found the cause (scratch script, every 4th R2r frame, same seeds; 227 frames): measured over model median
  1.10 with the chapter's simulation and 1.11 with movers and ghosts off, so not the movers alone. With movers off and
  the mean error removed, 0.0491 against 0.0490 (1.004): the excess without movers is the mean error, -0.025 m/s
  vertical, the errors-in-variables bias already recorded under R3. With movers on and the mean removed, 1.063, and
  the vertical standard deviation 0.096 against 0.075 m/s predicted: the slow movers of R3.
- Status: R2r open. The bound is right for the first-order model; the model omits the errors-in-variables bias and
  the movers inside the gate, as its docstring said before the run. Nothing was adjusted after the result.

## 2026-12-22 Source review: a second value for the lever arm (no code, check or result changed)

- The fitted lever arm (0.60 +- 0.03 m) had no independent value beside it. The KITTI mounting drawing (Geiger et al. 2013,
  p. 2, Fig. 3, read as an image) gives 2.71 - 1.68 - 0.27 = 0.76 m from the rear axle to the Velodyne, five standard errors
  away. Tyre slip (the no-slide point moves ahead of the axle) and noise in the yaw-rate regressor both push the fit
  this way; no test separates them. The text now gives both numbers. Status: open. Deciding test: fit r_x in two speed
  bands; slip makes it fall with speed squared, regressor noise makes it fall with small yaw-rate range.
- The papers by Kellner et al. (2013) and Doer and Trommer (2020) have no open copy found; both stay cited through the Handbook.
