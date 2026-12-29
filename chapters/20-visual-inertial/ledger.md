# Chapter 20 ledger

## 2026-12-25 L1/M3, the kilometre divergence: the prior was not the cause

- The entry of smoke run 1 closed it with "the b_a sigma is the cause". Test: the same 600 frames of V2_01 with sigma_ba 0.05, 0.1, 0.2 and 0.5 give 19 to 20 mm
  today (`bias_prior.py`), and the damping repaired on 24 December makes no difference to that
- Replay of the versions in the history, each with its own start: c93d7a7, the first one with this chapter, gives 26.3, 26.9 and 25.4 mm for 0.05,
  0.1 and 0.2, and 18.4 mm for the pair (0.001, 0.1) that had given 548 m. 57e8d69, a day older, gives 82 to 89 mm. No committed version diverges
- So the run of 2323 m came from a version that was never committed, and a bug in it was removed by one of the repairs D1 to D4 or M1. Which one is lost. Withdrawn: the prior as
  the cause. The text now shows the sensitivity instead
- L1 and M3 no longer rest on a setting chosen after a failure: four settings over a factor of ten change the ATE by about 1 mm
- Lesson: after a repair, put the setting back that failed

## 2026-12-24 The window's damping forgot the landmarks. C1 and C2 of the entry below pass after the repair

- Cause: `Window.optimize` raised the damping of the keyframes' states after a refused step and left the landmarks' blocks undamped. One
  landmark whose full step overshoots made all eight tries fail, and the whole window stayed where it was. The flaw is as old as the
  window. Repair in `_reduced` and its compiled twin: lam goes on the landmarks' blocks before they are eliminated
- Correction of the entry below: "it is linearisation, not the solver's stopping" was wrong. 20 iterations changed nothing
  because every one of them began with the same refused step. The test could not tell the two apart, and I took it as if it could
- Suspects tested and refuted first (`tools/window_fej.py`, 64 flights, velocity NEES 5.76 before): marginalising at the true states and
  landmarks 5.34, first estimates 5.79, no landmark below 10 px of disparity 9.41, a landmark behind a camera that blocks every step
  (0 of 9536 solves had one). What led to the cause was looking at the worst flights: landmarks 1 to 6 m off after 11 observations,
  with residuals of up to 97 px
- Criterion, written before the run: fewer than 1 % unconverged solves and both means inside their bands; then the same on 64 fresh
  flights with a position error that is not larger. Result: unconverged 768 to 0 of 9536, velocity 5.76 to 3.22, pose 6.83 to 5.15.
  Fresh flights: 866 to 0, 5.94 to 3.22, 7.95 to 6.17, position RMS 2.6 mm smaller (99 % interval 0.7 to 4.6)
- `tools/window_nees.py` with unchanged limits: C1 PASS (5.15, 3.22). C2 PASS: the Huber weights change the NEES by 0.982 (pose) and
  0.985 (velocity), theory 0.922 to 1. The theory was right and the solver was not
- Without marginalisation (50 keyframes, 5 s), left open in the entry below: largest velocity NEES 6508 to 11, mean 709 to 2.74, position 43.2 to
  9.6 mm. The same cause
- Full runs of chapters 20, 21, 32 and 34 with the repaired window: no check changes its outcome. The tightly coupled results stay within 0.1 mm. The stereo-only window on V2_01 goes
  from 234.1 to 158.1 mm, its tilt from 2.06 to 3.58 degrees; V2_02 207.7 to 206.1 mm. One flight each, so no claim that it is better in general
- Test: `test_one_landmark_that_overshoots_does_not_stop_the_window`, fails with the old damping in NumPy and in the kernel
- Cost: under an hour for this entry; the wrong conclusion below stood for half a day. Detectable since the first version of the
  window (c93d7a7, 18 December): the decrease that a full step still promises was never looked at

## 2026-12-24 The covariance of the sliding window, tested for the first time: honest with Huber weights, not without (cause found, entry above)

- `Window` could not return a covariance, so nothing had tested it. `Window.covariance` does now. `tools/window_nees.py`, criteria written
  before the first run: 64 simulated flights of 15 s, start drawn from the prior, scored once at the last frame. It finds a variance
  wrong by 1.29 (pose) or 1.43 (velocity)
- The smoke run failed K2 (2.1e-6 against 1e-6): the covariance held the ridge that steadies the landmarks' elimination. Test: the
  difference falls in proportion to the ridge, to 1e-10 without it. The method now eliminates exactly, the limit is unchanged, K2 3.6e-9
- C1, least squares without Huber: pose NEES 6.83 (band 4.86 to 7.29) PASS, velocity 5.76 (2.21 to 3.93) FAIL
- C2, the default Huber weights change the NEES by 0.74 (pose) and 0.55 (velocity) where theory allows 0.92 to 1: FAIL. The theory is
  linear, and C1 shows the window is not
- Cause (`tools/window_nees_cause.py`, same flights): with a tenth of the noise the velocity NEES is 3.21 and the pose 5.15, both inside.
  20 iterations instead of 4 change nothing (5.68). So it is linearisation at 1 px of noise, not the solver's stopping
- Not separated: how much comes from marginalising at a rough estimate. The arm without marginalisation diverged on some flights
  (largest NEES 6508), which is a finding of its own and open
- Seen, not registered: with the default weights both means lie inside the bands (5.06 and 3.18). Use the window's covariance with them

## Development, before validate.py existed (declared in its docstring)

D1. The FEJ MSCKF diverged near 19 s of a simulated flight. Test: the smallest eigenvalue of the covariance's
correlation matrix and the asymmetry |P - P^T| per step; the asymmetry grew exponentially from 1e-16. Cause: rounding
in Phi P Phi^T and the update is never symmetrised, and FEJ Jacobians differ from the current-estimate ones, so the
error compounds. Fix: P = (P + P^T)/2 after propagation and after every update. Closed.

D2. The sliding window diverged on V2_01 after about 8 s. Test: the cost of the accepted steps contained points with
negative depth whose residual was set to zero, and the cost fell as more points went behind the camera. Cause: a
cost that rewards dropping a point. Fix: a point behind the camera adds 1e3 to the cost and gets zero weight in the
linear system. Closed.

D3. Marginalisation policy. (a) Marginalising landmarks and deleting their remaining observations left new keyframes
with too few points. (b) An OKVIS-style drop of the oldest keyframe's measurements removed the gauge prior; the
prior's pose block was zero and the normal matrix singular (LinAlgError at the second marginalisation). Kept policy:
the oldest keyframe and every landmark it sees are marginalised with all their observations; tracks that continue are
re-created as new landmarks, so their later observations are counted again. The double counting is an approximation
named in the chapter. Closed, approximation kept.

D4. The stereo-only window's constant-velocity guess compounded into a wrong start at fast turns (V2_02). Test:
the first-iteration cost against the converged cost per keyframe. Fix: PnP-RANSAC on the stereo points gives the
initial guess. Closed.

## Smoke run 1 (2026-12-17, V2_01 first 600 frames, 15 s simulations, 16 NEES runs): FAIL

L1 and M3 (V2_01). The window's ATE was 2323 m. Test separating prior from window: with the first-keyframe prior
sigma_phi = 0.01, sigma_ba = 0.05 the ATE is 23 mm; with sigma_phi = 1e-3, sigma_ba = 0.1 it is 548 m. The b_a
sigma is the cause. During the stationary start the attitude error about horizontal axes and the accelerometer bias
enter the IMU residual as one direction (SLAM Handbook Table 11.1, p. 342: no rotation leaves them coupled), and a
0.1 m/s^2 prior lets the solver trade tilt against bias until gravity leaks into position. Fix, a configuration
change, not a check change: sigma_ba = 0.05 in SIG_EU. Smoke run 2: L1 and M3 pass (23.0 mm, ratio 1.33). Closed.

I2. Ratio of smallest singular values 8e-3 against at most 1e-6. Tests: (a) the "constant velocity" simulated truth
holds an RMS acceleration of 1.2 mm/s^2 (strapdown of a rotating body with Euler integration; the figure eight holds
1.43 m/s^2); (b) with the lever arm removed (t_BC = 0) the smallest singular value falls from 1.2e-4 to 2e-5. Cause:
the criterion assumed exactly zero acceleration and no lever arm; the simulation holds a little of both, and each
carries scale information. The scale is still lost in practice: with sensor noise the constant-velocity alignment
returns s = 1.89 against 0.998 on the figure eight. The check stays FAIL as written. Status: cause found, open.

W1. The window's position RMSE (41.2 mm) is above the MSCKF's (32.3 mm) on the same 15 s simulation. Tests: ten
LM iterations instead of four give 41.1 mm (not convergence); a 20-keyframe window gives 24.9 mm (post hoc value
w_win20_mm). Cause: the 1 s window with the D3 marginalisation loses information that the MSCKF's covariance keeps.
The check stays FAIL. Status: cause found, open.

F1. Median |s - 1| 0.122 (least-acceleration third) against 0.068 (most), ratio 1.8, needed 2. Test: the same
alignment with ground-truth poses as the visual input gives 0.085 against 0.036 (ratio 2.4) on the same 30 s, and
0.085 against 0.017 (ratio 5.1) on the 447 windows of both full sequences. Cause: stereo-VO pose noise adds a scale
error floor that does not depend on excitation, and the smoke's 30 s hold few windows. The full run decides; no
threshold changed.

ORB-SLAM3 mono-inertial (diagnostic only, not a check). Runs exit -6 or -11 with "corrupted double-linked list"
at shutdown under load about 190. Test: the saved trajectories have the row counts of a clean run (2182 and 2265
rows) and the crash comes after the save. The heap corruption's cause is not found; the trajectories are used only
as a diagnostic. Open.


Smoke run 2 (sigma_ba = 0.05): L1 and M3 pass on V2_01; I2, W1 and F1 fail as above. Smoke runs 3 and 4 (after M1's
fix and the post hoc diagnostics) give the same pattern.

## Full run 1 (2026-12-18): crashed

M1. LinAlgError "Singular matrix" in the window's landmark-block inverse on V2_02 (the smoke run covers only V2_01's
first 30 s). Test: a wrapper on np.linalg.inv printed the failing 3x3 blocks: finite, rank-deficient, entries 1e7 to
1e8 (a lone mono observation of a point close to the camera). Cause: the ridge of 1e-9 was absolute and vanished in
rounding against entries of that size. Fix: a ridge of 1e-9 (1 + trace) per block (slamfoundry/vio.py, _inv3). The
same window then ran V2_02 to the end. This moved the smoke's V2_01 window ATE from 23.0 to 26.2 mm. Closed.

## Full run 2 (2026-12-18)

F1 passes on the full set (ratio 2.1 on 447 windows), as the smoke-run entry predicted. Closed.

M3 V2_02. Window ATE 72.3 mm against 4 x 17.9 mm (ratio 4.04); V2_01 passes (1.27). Tests, post hoc: (a) starting
at EuRoC's accelerometer bias instead of zero gives the same ATE, so the start is not the cause; the window ends
about 0.1 m/s^2 from EuRoC's y bias whatever its start, while on V2_01 it ends close to it; (b) a 20-keyframe window
gives 63 mm (ratio 3.5), so window length explains part, as in W1; (c) the error is spread over the flight (RMS per
sixth 40 to 96 mm), not one event. The stereo-only front end alone reaches 666 mm with 12 deg RMS tilt on V2_02,
the most likely remaining cause, not yet tested. The check stays FAIL. Status: cause partly found, open.

W1 and I2 fail in the full run as in the smoke run (window 39.2 mm against MSCKF 32.2 mm; a 20-keyframe window
13.7 mm). Open, causes as above.

Cost: smoke runs about 1 min each (4 runs), full runs 3 min (crash) and 6.5 min, diagnosis about 1.5 h of
single-core tests. Earliest detection: L1/M3 and W1, I2, F1 at smoke run 1; M1 at full run 1 (not reachable by the
smoke subset); M3 V2_02 at full run 2.

## 2026-12-20 decision: I2, W1 and M3 retired; replacements registered

I decided on 2026-12-20 that I2, W1 and M3 could not pass as written. Their replacements were written in
`validate.py` before their first run (designs at the code).

I2r: constant velocity, R_B = I, t_BC = 0, camera positions in closed form, 20 IMU samples per interval of the
constant specific force; the smallest singular value of the column-scaled alignment system must be at most a rounding
bound built entry by entry (Weyl plus the SVD's backward error). Rule-8 control: the same flight with a 0.5 m/s^2
sinusoidal acceleration must exceed it.

W1r: 16 held-out seeds (500 to 515); pass if the 95 % t-interval of the paired difference window RMSE minus MSCKF RMSE
lies below zero. Smoke (15 s flights): mean +0.1 mm, interval [-5.5, +5.7] mm, FAIL. A test of the cause (scratch
script, the same seeds and flights): the per-seed differences run from -13.1 to +27.7 mm, sd 10.5 mm, median -3.4 mm,
window lower on 10 of 16. Seeds 502 and 504 have the window 17 and 28 mm worse; without the largest, mean -1.7 mm, sd
7.7 mm. No code fault: at 15 s the two estimators do not differ by more than the seed-to-seed spread. The full run
uses 60 s flights. Its result predates the slamfoundry IMU hold fix (below), like every estimator number in this chapter.

M3r (milestone M3; I kept the factor 4 and changed only the reference protocol and the run count): ORB-SLAM3
stereo-inertial with loop closing off (the authors' EuRoC.yaml plus `loopClosing: 0`, written to
$SLAM_EXTRA/orbslam3_runs/ch20_noloop/settings/, source untouched), at least 10 runs per sequence (12 started), each
started only when the 1-minute load is below the 32 cores and run serially (`--jobs 1 --quiet 32`); statistic: window
ATE over the median of the runs' ATE, with the distribution-free 95 % interval (x_(3), x_(10)) for 12 runs, coverage
0.961; pass if the interval's upper end, window / x_(3), is at most 4 and no log reports a loop or merge.

Status of M3r: not yet measured: slamfoundry IMU hold fix pending. The chapter 21 fixer measured a 2.48 ms forward-hold
lag in slamfoundry's IMU integration (imu.py, preint.py, vio.py); on V2_02 frames 0 to 400 the window's ATE is 58.6 mm as
shipped and 25.0 mm with the lag removed. M3r is judged after that fix and a rerun of this chapter. No ruling for M3
is recorded in `decisions.json` until M3r has a result, so M3 stays listed as open.

The reference runs. The first 12 smoke and 16 full no-loop runs (2026-12-20, 4 in parallel) started at 1-minute loads
of 176 to 365 on 32 cores; the example paces itself to real time and its local mapping falls behind under contention
(chapter 35's confound, CONTRIBUTING.md rule 9), so they are not valid and are kept apart in ch20_noloop/under_load/ (none
reported a loop or merge). Serial quiet-machine runs are queued (`--jobs 1 --quiet 32`, smoke then full);
`score_noloop.py` writes each run's ATE, loads and validity to ch20_noloop/[smoke/]ates.json for reuse (checked
against the five ch20_si V2_01 ATEs in results.json: identical to 0.1 mm).

Separate finding (not fixed; slamfoundry/vio.py, `Window.marginalize`, lines 588 to 595): after the oldest
keyframe is marginalised, a track that the remaining keyframes still see continues as a new landmark with its later
observations, which are then counted twice, once inside the prior and once as factors (entry D3). The prior is
therefore over-confident; W1 and M3's window numbers carry this approximation.

Full run, 2026-12-20 (slamfoundry's files byte-identical before the smoke and after the full run): I2r PASS, smallest
singular value 2.5e-16 against a rounding bound of 1.1e-13 (control with acceleration 1.1e-2). W1r FAIL on 60 s
flights: mean window minus MSCKF -6.5 mm, 95 % interval [-13.7, +0.7] mm, window lower on 11 of 16 seeds; the
interval crosses zero, so the claim is not shown. This result predates the slamfoundry IMU hold fix. M3r: not yet
measured (status recorded in results.json); M3 itself stays FAIL on V2_02 and open. I2, W1 and M3 fail as before.

## 2026-12-20 centred IMU hold and exact marginalisation in slamfoundry.vio; M3r measured

- Fix 1, centred hold: `vio.simulate` builds its truth with `imu.strapdown` (centred hold, chapter 18's ledger), the
  filter propagates each interval in two half steps (`Filter.propagate_interval`, the product of the two Jacobians,
  one step counted), `imu_between` includes both keyframe stamps, and the window's preintegration takes n + 1 samples
  (chapter 19's ledger). Before, every sample was held over [t_k, t_k+1), 2.48 ms late.
- Fix 2, marginalisation (the separate finding above, `Window.marginalize`): landmarks seen by the oldest keyframe now
  leave the window with all their observations; continuing tracks are no longer re-created, so nothing is counted
  twice. D3(a)'s collapse (new keyframes with too few points) did not recur: V2_02 frames 0 to 400, centred hold,
  ATE 24.1 mm with the old double counting, 25.9 mm with exact marginalisation.
- Tests, written before the fixes and failing on the old code: `tests/test_vio.py` simulated-truth order (error ratio
  2.0 when the rate doubles, forward hold; 4 now), noise-free reproduction (preintegration residual and filter below
  1e-10), `test_marginalisation_keeps_exactly_the_batch_information` (window information after marginalisation
  against the Schur complement of the batch: 9e-4 relative before, below 1e-6 after),
  `test_filter_interval_jacobian_against_central_differences`.
- validate.py: preintegration slices carry the end sample; I2r's rounding bound counts n_s + 1 samples per slice. No
  threshold or criterion changed. M3R_JUDGE set: 12 quiet runs per flight exist (all started below load 32; runs 09
  to 11 ended at loads up to 73).
- Smoke (load 34.5): same pass/fail pattern as before the fix; W1r FAIL +1.0 mm [-1.3, +3.3]; M3r PASS (V2_01
  smoke ratio 1.32, [1.12, 1.54]).
- Full run (load 40.7 at start; 21 min), before -> after:
  - M3r V2_01: not measured -> 1.26, 95 % interval [1.18, 1.37], coverage 0.961, 12 runs (median 36.1 mm), PASS.
    M3r V2_02: not measured -> 2.35, [2.25, 2.62], 12 runs (median 21.6 mm), PASS. No loop or merge in any log.
  - W1r: -6.5 mm [-13.7, +0.7], lower on 11 of 16 -> +2.0 mm [-0.6, +4.7], lower on 6 of 16; FAIL (as registered).
  - W1 (retired): window 39.2, MSCKF 32.2 mm FAIL -> 42.2, 55.5 mm PASS; 20-keyframe window 13.7 -> 29.8 mm. The
    explanation that the double-counted prior loses information the filter keeps is withdrawn (prose updated).
  - M3 (retired): V2_01 1.27 -> 1.37; V2_02 4.04 FAIL -> 2.82 PASS (window 72.3 -> 50.6 mm). The two fixes were not
    run separately on the full flights.
  - Other EuRoC values: V2_01 MSCKF 118.4 -> 174.0 mm, loose 255.5 -> 250.4, stereo only 240.4 -> 234.1; V2_02 MSCKF
    135.8 -> 79.5, loose 713.3 -> 220.3, stereo only 665.8 -> 207.7 (tilt 12.2 -> 2.3 deg), 20-keyframe window
    63.1 -> 44.6, EuRoC-bias start 72.3 -> 50.2. L1 PASS both. I3 within 0.1 mrad/s of before.
  - I2 (retired): ratio 8.2e-3 -> 7.6e-3, FAIL. Residual acceleration of the constant-velocity flight 1.2 -> 0.0
    mm/s^2: it was the forward hold; the explanation that blamed it is withdrawn; the lever arm remains (singular
    value without it 2e-5 -> 2e-8).
  - N1 5.92 -> 6.17, N2 std 5.50 -> 6.26 (PASS). S1 2.1e-15 -> 2.8e-15, S2 9.6e-15 -> 6.1e-14, I1 8.9e-16 -> 2e-14.
    F1 0.044 -> 0.041 (PASS). Exercise free scale -1.379 -> -1.164.
  - Timings (window 507 -> 232 ms per keyframe and others) were taken at different loads and are not comparable.
- Prose: callout, W1/W1r, M3/M3r, I2, the marginalisation paragraph (exact policy now), exercise 3 (now: put the
  double counting back), "When your numbers disagree" and table rows updated.

- 2026-12-20, after the IMU hold fix: W1 passes on its original criterion, so the decision retiring it no longer
  applies and is removed from decisions.json (a ruling applies only to a failing check). W1r stays registered beside it.

## 2026-12-22 review: corrections in the text (no code, check or result changed)

- "The scale is observable from a monocular camera only when the body accelerates" was too weak a condition, and the hand
  example that followed it is itself degenerate. SLAM Handbook Table 11.1 (pdf p. 342): constant acceleration leaves the
  scale unobservable. Test: `vio.align` on the example without a given gravity returns s = 1.905, g_x = -0.095 m/s^2 and a
  smallest singular value of 0.0021, on the line g_x = s - 2 derived by hand; with a = 2 sin 2t and five keyframes it
  returns s = 2.000 (smallest singular value 0.038). The text now says so. F1's excitation measure (RMS acceleration) has
  the same defect; F1 is unchanged and stays as recorded.
- "Time offsets and extrinsics ... @sec-continuous-time estimates them" pointed to chapter 22; it is chapter 21.
- sigma_ba = 0.05 m/s^2 is four times below the ADIS16448 data sheet's bias repeatability (20 mg, pdf p. 4). Stated in the text.

## 2026-12-24 full run after the repair of `vio.triangulate`

- Steps that make the fit worse are halved (docs/msckf-diagnosis.md, step 9). Smoke, then full run: no verdict changed (I2 and W1r fail as before). EuRoC errors unchanged to the printed digit.
- Moved, simulation: N1 6.17 -> 6.46, N2 std 6.26 -> 6.51, yaw 1.08 and 0.98 -> 1.15 and 1.11; W1's seed, MSCKF 55.5 -> 47.5 mm; W1r difference +2.0 [-0.6, +4.7] -> +1.2 [-1.6, +3.9] mm;
  the observability matrix has 7 tracks more. Times differ too; the machine was not idle in either run.

## 2026-12-28 first estimates in the window

- `vio.Window` with an IMU keeps the first estimates of the states that its prior touches (`fej=None`, on with an IMU, off for stereo only). Every filter run here named `fej` already.
  Why: without them the window gained information along global position and yaw (`tests/test_first_estimates.py`)
- Expected, written before the runs from the compiled code: V2_01 44.8 mm, V2_02 43.9, with 20 keyframes 41.8, from EuRoC's bias 43.8; W1r's difference +1.1 mm; the four values of `bias_prior.py`
  17.8, 18.5, 19.0 and 19.1; nothing else moves. All hold within 0.1 mm
- Smoke: I2, W1 and W1r fail, as they did with the old window; every other check passes
- Full run: no verdict changes, I2 and W1r fail as before. Before -> after, window only: V2_01 45.5 -> 44.8 mm (yaw-only alignment 47.8 -> 46.9), V2_02 50.6 -> 43.9 (56.0 -> 50.0), 20 keyframes 44.6 -> 41.8,
  EuRoC's bias 50.2 -> 43.8. M3 1.37 -> 1.35 and 2.82 -> 2.45. M3r 1.26 [1.18, 1.37] -> 1.24 [1.16, 1.34] and 2.35 [2.25, 2.62] -> 2.04 [1.95, 2.27].
  W1 42.2 -> 42.4 mm, W1r +1.2 [-1.6, +3.9] -> +1.1 [-1.7, +3.9]. `bias_prior.py` 18.8, 19.0, 19.7, 20.3 -> 17.8, 18.5, 18.9, 19.1
- The 6.7 mm on V2_02 is one run of the tracker. On this flight the window was not repeated with noise in the images, so it is no proof of a gain; over six such runs each on four other flights
  the ATE moves by -2.7 to +2.8 mm (`tools/window_flights.py`)
- `window_damping.py` was not run again and names `fej=False`: it compares two dampings of the window of its day. The times of this run come from a loaded machine and are not comparable
- Text: the shown marginalisation, the paragraph on first estimates, and a sentence on W1r ("almost all above zero") that the interval did not support

## 2026-12-29 the stereo-only window keeps the landmarks its newest keyframe sees

- Marginalising every landmark of the oldest keyframe left the window without an IMU with no landmark in common between old and new keyframes: on V2_01 at rest the prior's information on the global pose fell from
  2e3 to 8e-9 by keyframe 20, the same in 60-digit arithmetic, so it was not rounding. Now only the landmarks the newest keyframe no longer sees are marginalised, and a prior on the oldest keyframe holds the gauge.
  The window with an IMU is unchanged (the same rule made its ATE 1.37 times as large on five flights, `docs/known-issues.md`)
- A limit set before the run failed and stays failed: ATE on V2_01, six tracking runs, at most 1.05 times the old one; it was 1.107 (99.7 -> 110.4 mm). The other four flights improved: V1_01 828 -> 389, MH_01 97 -> 84,
  MH_03 295 -> 143, V2_02 366 -> 173 mm
- The chapter's V2_01 run is the first of those six: stereo only 158.1 -> 225.1 mm, loose filter 160.8 -> 250.6. Up to keyframe 1050 of 1140 it is 98.5 -> 86.2 mm; the loss is in the landing. V2_02: stereo only
  206.1 -> 165.7, loose 218.4 -> 177.1. The window with an IMU is the same to the printed digit (it starts from a stereo window of 21 keyframes, which moved by less than that)
- Smoke (V2_01, 30 s): I2, W1 and W1r fail as before, and now F1 too (ratio 2.4 -> 1.8: the scale error of the windows with little acceleration fell from 0.146 to 0.111). The full run passes F1 (2.2 -> 2.4)
- Full run: no other verdict changes, I2 and W1r fail as before. Times: the first run had its 24 processes on 5 cores (1111 and 685 ms per keyframe); a second one on 31 cores gave 145 and 126 ms, and every other value the same
- `window_damping.py` (an IMU window) was rerun for two of its six sets, the 64 flights of seeds 900 on with either damping: pose and velocity NEES, position error and stuck solves equal the stored values to the
  printed digits. The other four were not rerun; their stored values stand
