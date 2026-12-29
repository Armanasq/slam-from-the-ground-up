# Chapter 21 ledger

## Smoke run 1 (2026-12-18, V2_01 first 600 frames, 20 simulations): FAIL on C1, M2, S2 (t_d), V2

Criteria were written in validate.py before this run and were not changed afterwards. Work stopped after the smoke
until each failure had a test that found its cause.

C1. t_d = 2.41 ms (sd 0.07 ms) against |t_d| <= 2 ms. Test: the same solve with the IMU stamps moved back by half a
sample (2.5 ms) gives -0.09 ms; with the ground-truth orientations in place of the camera rotations, 3.06 ms becomes
0.56 ms under the same change. Cause: slamfoundry.calib integrates the gyro with a zero-order hold, each sample applied
over the interval that follows it. If a sample is the rate at its own stamp, the hold delays the integrated rotation by
half a sample, and the estimator puts that 2.5 ms into t_d. The rotation estimate does not move (0.2617 deg either
way). The integration scheme was kept, because it is the one slamfoundry.imu and slamfoundry.preint use and the simulations
are built on; the shifted solve is recorded as the post hoc value c1_mid_td_ms. Status: cause found, open (it is
undecided whether the library's convention or the check's expectation is the one to change).

M2. A 10 ms offset raised the window's ATE from 26.2 to 45.0 mm, against a predicted change below the 9.3 mm floor.
The prediction assumed the estimate would only lag by v t_d. Tests: (a) scored at the instants the images were taken,
the ATE is 45.6 mm, so the lag is not the cause; (b) the window on shifted stamps started from the unshifted
initialisation gives 45.0 mm, and the shifted initialisation followed by the window on correct stamps gives 26.2 mm,
so the window, not the initialisation, carries the damage; (c) a 0.01 deg extrinsic perturbation leaves 26.2 mm, so
the window is not chaotic and the change belongs to the offset; (d) -10 ms gives 32.5 mm. If the window adds an error
proportional to the effective offset in quadrature, and the effective offset already includes the 2.5 ms of C1
(slamfoundry.preint uses the same zero-order hold), then +10 ms and -10 ms are 12.5 and 7.5 ms effective; a single
coefficient fitted to +10 ms predicts 33.6 mm for -10 ms, against 32.5 measured. The dose response over 5, 10, 20 and
40 ms is 34.4, 45.0, 65.6 and 127.6 mm. Cause found at the level of the check: the prediction left out the
conflict between the IMU factors and the vision inside the window. Which residual carries that conflict was not
separated. Status: open.

S2 (t_d). Mean NEES 2.85 against the band 0.37 to 2.00; R_BC passes (2.36 of 3). Tests on 60 runs: the estimates are
unbiased (mean error -0.007 ms) and the residual sigma matches the white-noise prediction (5.38e-5 against 5.37e-5
rad), but the spread is 1.59 times the reported sd; without the Huber weight 1.62; at a tenth of the gyro noise 0.92.
Cause: the excess grows faster than the noise, which points at the gyro samples read at the interval ends by the t_d
Jacobian (eq-td-rot-jac uses the measured rate there): an errors-in-variables effect that vanishes at low noise. The
reported t_d sd is therefore about 1.6 times too small at EuRoC's gyro noise on this simulation. Post hoc values
s2_sd_ratio and s2_sd_ratio_low. Status: cause found, open.

V2. The Vicon marker rotation is 1.14 deg from the ground truth's rotation, against 0.5 deg. Test: the solve on the
whole flight gives 0.49 deg; on the smoke's 30 s the weakest direction's sd is 0.49 deg, as large as the bound. Cause:
the smoke's 30 s cannot resolve the check (Vicon rotation noise of 3 mrad per 0.1 s against 0.26 mrad for the
camera). The full run decides. Status: cause found; the full run's outcome is below.

Cost: smoke run 3 min; diagnosis 4 min of runs (one script, 12 processes) and about 30 minutes of reading. Earliest
detection: all four at smoke run 1.

## Full run (2026-12-18, all of V2_01): FAIL on C1, M2, S2 (t_d); V2 passes at its bound

C1. t_d = 2.52 ms (sd 0.04 ms); with the IMU stamps moved back half a sample, 0.02 ms (c1_mid_td_ms). Same cause as
the smoke entry. Open.

M2. ATE 42.4 -> 62.3 mm at 10 ms (change +19.9 against the 9.3 mm floor). At the true capture times 63.1 mm; from the
unshifted initialisation 62.3 mm; at -10 ms 61.7 mm. The smoke's asymmetry between +10 and -10 ms (45.0 against
32.5 mm), and with it the smoke entry's quadrature-with-2.5-ms account, does not hold on the whole flight: the full
run is symmetric within 0.6 mm. That account is withdrawn. What stands: neither the lag nor the initialisation; the
window's own IMU-vision conflict. Open.

S2. Same values (simulations do not depend on the smoke flag): spread 1.66 times the reported sd at EuRoC's gyro noise,
1.01 at a tenth. Open.

V2. 0.500 deg against <= 0.5 deg on the whole flight: it passes at the third decimal. The smoke entry's cause (30 s
cannot resolve the bound) is consistent with this. Recorded as a pass at the bound; a reader should not read it as a
margin.

Finding without a check (a meaningless number in the output). o2_rot_ratio came out -0.4, impossible for an
information matrix. Test: with a constant rate, all three eigenvalues of the R_BC marginal information are at
rounding level (1e-16), and so are their ratio's numerator and denominator. Cause: under a constant rate the gyro
bias absorbs any change of R_BC, so the whole rotation is unobservable, not one direction. The ratio is 0/0. Post
hoc value o2_rot_max_rel (largest eigenvalue against O3's) replaces it in the text. O2's check, on t_d only, is
unaffected.

Cost: two full runs (8 min each, one killed by a pkill that matched its own shell) and one more for the post hoc value.

## Fix of C1's cause (2026-12-20): slamfoundry.calib.gyro_delta integrates with a centred hold

C1, root cause. `gyro_delta` held each gyro sample over [t_k, t_k+1), the interval after its stamp. For a sample
that is the rate at its stamp, that is a rectangle rule with a first-order error: the integrated rotation lags by half
a sample (2.5 ms at 200 Hz), and the solve moves that lag into t_d. Test, written before the fix and failing on the
old code: `tests/test_calib.py::test_gyro_delta_is_second_order_against_analytic_rotation`. A rotation about a fixed
axis at a(t) = 1 + 0.8 sin 3t has a closed-form angle; the expected error of a centred hold is O(dt^2), bounded by
2 dt^2 rad. The forward hold gave 3.5e-3 rad at dt = 5 ms (bound 5e-5). Its effective lag on the same signal is 2.48 ms.

Fix. Each sample is held over the interval centred on its stamp, with edges halfway between samples (the midpoint
rule); the API is unchanged. On the same test: 9.1e-6 rad at 5 ms and 2.3e-6 rad at 2.5 ms (ratio 4.0, second order),
with an effective lag of -0.02 ms. `simulate_rotation` builds its truth with the same hold, so S1 stays exact. The
by-hand test `test_gyro_delta_piecewise_by_hand` pinned the forward hold; its hand product now uses the centred cells.
A continuous-truth simulation (50 substeps per sample, gyro read at its stamps, true t_d = 0) returns 3e-5 ms.

Outcome on the original criteria (smoke, then full run, thresholds unchanged):
- C1 passes: t_d = -0.09 ms (smoke) and 0.02 ms (sd 0.04 ms, full), was 2.41 and 2.52 ms. c1_mid_td_ms is now -2.48:
  moving the stamps back by half a sample now moves the estimate by half a sample, as predicted.
- S2 (t_d) passes: mean NEES 1.06 (was 2.85), spread over reported sd 0.99 at EuRoC's noise (was 1.66), 1.00 at a
  tenth. The smoke entry's account, an errors-in-variables effect in the t_d Jacobian, is withdrawn: the excess went
  with the integration fix. Simulation and estimator changed together, so which of the two carried it is not isolated.
- V1 now fails, see below. C2, C3, F1, M1, O1-O3, S1, H1, J1, J2 keep their outcomes. V2 passes at its bound (0.500 deg),
  and M2 still fails (62.3 mm against 42.4 mm); the window does not use gyro_delta.

Status: C1 and S2 pass after the fix.

## V1 fails after the C1 fix (2026-12-20): open

V1. 0.2116 s against chapter 22's 0.2140 s (bound 2 ms), and 0.2103 s in the smoke. It was 0.2141 s with the forward
hold. Tests:
(a) An independent estimate: centred differences of the Vicon rotations, Log(R_k-1^T R_k+1) / 2 dt, the rate at t_k,
against the linearly interpolated |gyro|, gives 0.2138 s. Chapter 22's value is confirmed by a method that shares
none of its code.
(b) On the same data, the solve depends on its start: 0.2116 s from the grid's 0.210 s and 0.2138 s from 0.214 s, with
no change at 60 iterations. Over the whole IMU record: 0.2126 and 0.2145 s.
(c) The cost profile over t_d (R_BC and bias re-solved at each value, 0.5 ms grid) is almost flat. Mean r^2 changes by
0.24 % between 211 and 214 ms, with its least-squares minimum near 211.2 ms; the Huber-weighted solve stops where it
starts on that plateau.
Finding: the rotation solve on 0.1 s Vicon increments, now unbiased against analytic and simulated truth, disagrees by
about 2.5 ms with two point-sample methods on the same Vicon and gyro data. With the forward hold the half sample
cancelled that gap. Which side carries the 2.5 ms (a time convention in the Vicon poses, or something in the
integrated solve) is not separated. Status: open.

## Sibling modules with the same forward hold (measured; not changed in this task)

Each holds sample k over [t_k, t_k+1). Effective lag on the analytic signal above, 5 ms samples over 1 s: 2.48 ms in
every case. slamfoundry/imu.py:75 (`strapdown_step`, R @ so3_exp(w dt) and the velocity and position updates) and
slamfoundry/preint.py:66 and 97-99 (dR, dv, dp; the dv lag is also 2.48 ms). In slamfoundry/vio.py, `imu_between` (268-273)
passes the samples to preint, `simulate` (152) and the MSCKF `propagate` (710) call `strapdown_step`. Chapter 20's
window therefore sees the IMU 2.5 ms late. Short test on V2_02, first 400 frames, chapter 20's window, ATE at SE(3):
IMU as shipped 58.6 mm; samples replaced by (g_k + g_k+1)/2, so the forward hold becomes the midpoint rule (checked:
lag -0.02 ms on the analytic signal) 25.0 mm; control with the same smoothing and a 7.5 ms lag, (g_k-1 + g_k)/2,
88.2 mm. The ATE rises with the lag, not with the smoothing. A first test that shifted the camera stamps by 2.5 ms was
invalid: `imu_between` selects whole samples, so sub-sample shifts either change nothing or move a full sample. How
much of chapter 20's 72.3 mm on the whole V2_02 flight comes from this lag was not measured.

Cost: smoke 4 min, full run 39 min (shared machine, load above 100), about 25 min of tests.

## 2026-12-20 V1: solver ruled out by a test; rerun after the slamfoundry IMU hold and marginalisation fixes

V1 cause test (`v1_cause.py`, Vicon V2_01, the stamps validate.py uses; numbers 2026-12-20 at loads 26 to 65):
- Huber, scale frozen after the first iteration: starts 206, 210 ms -> 211.31 ms; 214, 218 ms -> 213.51 ms.
- Plain least squares: 206, 210 -> 211.253 ms; 214, 218 -> 213.652 ms.
- Huber with one fixed scale (6.416e-3 rad) for both basins: 211.307 ms, cost 904.81; 213.509 ms, cost 906.91.
- Solver as shipped (scale re-estimated each iteration, 60 iterations): 206 to 212 -> 211.555; 214 to 218 -> 213.753.
- Profile (fix_td, 0.2 ms grid): least-squares minimum 211.2 ms, a second shallow dip at 213.6 ms.
Finding: the cost has two local minima about 2.3 ms apart in every variant; the lower is at 211.3 ms, and the coarse
grid's start (210 ms) lies in its basin. The solver reaches the global minimum: not a solver defect, calib.py not
changed, the bound not touched. V1 stays FAIL (0.2116 s). Chapter 22's 0.2140 s and the point-sample 0.2138 s sit at
the second minimum. Untested hypothesis: the Vicon stamps' median phase on the 5 ms IMU grid is
4.16 ms, so the interval ends cross the hold's cell edges together near t_d = 213.34 ms; with a piecewise-constant
rate, that synchronised kink can make the second dip. A test would redo the profile with a rate model that is not
piecewise constant (linear between samples).

Rerun after the fixes of chapter 20's ledger (slamfoundry.imu, preint, vio; this chapter's code and thresholds unchanged;
calib.py changed only in its module docstring):
- Smoke (load 18.7): same outcomes as before (V1, V2, M2 FAIL in the smoke as before). M1 26.2 -> 18.8 mm (chapter
  20's smoke value), M2 change +18.8 -> +9.4 mm (floor 9.3, FAIL).
- Full (load 13.9, 11.7 min), before -> after: V1 0.2116 s unchanged (FAIL). V2 0.500 deg unchanged (PASS).
  C1 +0.02 -> -0.01 ms (sd 0.05), C2 0.073 -> 0.090 deg, F1 1.73 -> 1.71 against 0.663 -> 0.621 mrad (PASS).
  M1 42.4 -> 45.5 mm, equal to chapter 20's new value (PASS). M2 ATE 62.3 -> 60.8 mm, change +19.9 -> +15.3 mm
  against the 9.3 mm floor (FAIL, open).
  Injection table: rotation 1/2/5 deg 62.2/91.7/199.2 -> 73.6/112.3/242.6 mm; lever arm 2/5/10 cm 46.9/62.7/99.9 ->
  51.6/67.1/101.8 mm; offset 5/10/20/40 ms 49.0/62.3/100.8/211.9 -> 46.4/60.8/113.6/239.8 mm; -10 ms 61.7 -> 83.6 mm.
  Accelerometer-bias share of eq-ba-absorb for 1/2/5 deg 0.22/0.22/0.17 -> 0.02/0.02/-0.00.
- Explanations withdrawn in the prose: "the bias takes about a fifth of the mismatch" (now about none), "the same
  damage as a 10 ms offset" for 1 deg (now more), "the damage does not depend on the sign" (-10 ms now 83.6 against
  60.8 mm). Timings (vio_sec 969 -> 311) were taken at a different load and are not comparable.

## 2026-12-22 review: two statements corrected in the text (no code, check or result changed)

- "Chapter 20's preintegration still uses the forward hold": stale. `slamfoundry.preint` and `slamfoundry.vio` have used the centred
  hold since 20 December 2026 (`slamfoundry/calib.py`, docstring lines 11-13; `slamfoundry/preint.py:49`).
- "The one state that can absorb a constant body-frame offset is the accelerometer bias": a constant tilt of the whole
  window by R_WB delta absorbs it too, as long as R_WB delta stays constant (no yaw). Derivation: with
  R' = Exp(e) R Exp(-delta) and a = 0, the predicted specific force is Exp(delta) R^T Exp(-e)(-g), equal to R^T(-g) when
  Exp(e) = R Exp(delta) R^T. SE(3) alignment hides that tilt. The text now names both.

## 2026-12-23 stamps between IMU samples: a library bug this chapter should have caught (`stamps.py`, diagnostic, no check changed)

- `vio.imu_between` integrated only the samples between two stamps; off the 5 ms grid each 100 ms interval lost 5 ms. Found through the exam's practice
  draws (chapter 36's ledger), fixed in `slamfoundry/vio.py`. This chapter injects 5, 10, 20, 40 and -10 ms, all on the grid, so its checks could not see it and
  its numbers do not change (bit-identical on 250 frames of V2_01).
- `calib.gyro_delta`, written for this chapter, already handled partial intervals; the window did not use it. Two implementations of one idea, one tested.
- Smoke: first run failed its known answer (equal on the grid) because the copy of the old code used 0.005 s where the library used the median
  spacing; the copy was corrected, the criterion kept.

## 2026-12-28 chapter 20's window keeps first estimates now (its ledger, same date)

- Expected, written before the run from the compiled code: baseline 44.8 mm; rotation 1/2/5 deg 71.2, 110.5, 244.5; lever arm 2/5/10 cm 50.0, 65.3, 99.5; offset 5/10/20/40/-10 ms 44.9, 58.5, 105.7, 208.8, 82.4;
  the calibrations, the clock offset and every hand example unchanged. All hold to the printed digit
- Smoke: V1 and V2 fail as before, and M2 passes, which it did not before: on the first 30 s the change at 10 ms is -2.1 mm instead of +9.4. Cause, by a test: the same smoke with `fej=False` gives back
  the old +9.4 mm and all other values. So it is the window, and on 30 s only; the full flight decides
- Full run: V1 (0.2116 s) and M2 fail as before. M2 60.8 against 45.5 mm (+15.3) -> 58.5 against 44.8 (+13.7), floor 9.3. Table before -> after: rotation 73.6/112.3/242.6 -> 71.2/110.5/244.5 mm, lever arm
  51.6/67.1/101.8 -> 50.0/65.3/99.5, offset 46.4/60.8/113.6/239.7 -> 44.9/58.5/105.7/208.8, -10 ms 83.6 -> 82.4. No sentence of the text is contradicted
- `stamps.py`: smoke and full run pass their known answers (equal on the grid, and equal to this lab's 45.0 and 58.6 mm at the true times). Integrating from sample to sample costs 277 to 295 mm (272 to 290 before)
- The times come from a loaded machine and are not comparable

## 2026-12-29 rerun after the stereo-only window changed

- The camera rotations come from chapter 20's stereo-only window, which now keeps the landmarks its newest keyframe sees. Full run: no verdict changes, V1 and M2 fail as before
- Moved: the rotation residual 0.35 -> 0.30 mrad per interval, R_BC against `sensor.yaml` 0.10 -> 0.04 deg, t_d on V2_01 -0.02 -> 0.02 ms, F1's rise in the top 5 % 1.66 -> 1.82 mrad. The window's ATE and the injections are unchanged
- Two sentences corrected. "About two and a half standard deviations" did not match the stored values before this change either (0.10 over 0.029 deg), and the spread over 20 s windows is two to three times, not about two
