# Chapter 22 ledger

## Owner's ruling (2026-12-20): L2, L6, L7 recorded as findings about the reference

- Ruling (Arman, 2026-12-20): L2, L6 and L7 are findings: the Vicon-minus-ground-truth error is coloured between 0.2
  and 5 Hz (P1, P2). Recorded in `decisions.json`; `results.json` keeps every check as measured.
- Verified before recording. L6: P1 accounts for the 0.2 to 5 Hz gyro residual (27.1, 39.4, 19.4 mrad/s against
  26.4, 38.0, 19.6 from the orientation difference). The gyro cannot carry it: imu0/sensor.yaml's white noise,
  1.6968e-4 rad/s/sqrt(Hz), gives 0.37 mrad/s over 0.2 to 5 Hz. L7: P2 gives 0.200 of the 0.229 m/s^2 residual;
  removed in quadrature 0.11 m/s^2 remains, and 0.155 m/s^2 with the ground-truth fit (T8), both under the 1.5 x
  0.123 = 0.185 bound; the accelerometer's white noise over the band is 4.4 mm/s^2. L2: with the ground-truth poses as
  regressor the same estimator recovers the rotation to 0.17 deg, inside 0.5 deg (T11).
- Not settled by the ruling: which reference, the Vicon or the ground truth's batch fit, carries the low-band error;
  and the 0.13 to 0.16 m/s^2 accelerometer remainder of T8, cause not found.
- Reruns, no code changed: smoke (first 40 s) same outcomes as before (L6, L7 fail; L2 passes at 0.333 deg); full
  run identical to the previous one (L2 0.757 deg, L6 47.0 against 1.5 x 30.2 mrad/s, L7 0.229 against 1.5 x 0.123
  m/s^2), no warnings. Load average at the start (75.7, 35.1, 19.5); no check is timed.

## 2026-12-20 L5 knot-spacing curve: the Vicon noise level was the MAD, not the standard deviation (fixed); L5 passes, L6 and L7 stay failed

- Cause (verified): `validate.py` set the Vicon rotation and position noise (sig_th, sig_p) from the median absolute
  deviation of the 4th differences. A least-squares spline passes the noise's full variance, and the noise is
  heavy-tailed (T1 below): the standard deviation is 1.33, 1.21, 1.41 times the MAD level on x, y, z (rotation 2.8,
  3.3, 2.5 mrad against 2.1, 2.7, 1.8). The Vicon term, which dominates at short spacings, was predicted too small
  by that factor, which is where L5 failed.
- Fix: sig_th and sig_p are the standard deviation of the same 4th differences, divided by sqrt(70) as before.
  Thresholds and checks unchanged.
- Outcome, full run: L5 passes, measured / predicted 1.00 to 1.22 (before 1.00 to 1.55). L4 still passes (1.18, 1.17,
  1.10; before 1.21, 1.19, 1.13). L6 still fails, 47.0 against 1.5 x 30.2 mrad/s (before 1.5 x 24.1): the
  coloured 0.2 to 5 Hz reference error of the entry below, which P1 accounts for, is not in the white-noise model.
  L7 still fails, 0.229 against 1.5 x 0.123 m/s^2 (before 0.119), same cause (P2) plus the open remainder (T8).
  Smoke (first 40 s): L4 and L5 pass, L6 and L7 fail. L2 unchanged (fails, its own entry).
- Cost: detectable before the run; T1 measured the 1.2 to 1.4 ratio on 2026-12-17 without it reaching the
  prediction.

## 2026-12-17 L4, L5, L6 predicted gyro floor: smoke FAIL (L4, L5, L6), full-run FAIL (L5, L6), open (L5 fixed 2026-12-20, entry above)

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
- Ruled a finding (2026-12-20, top entry). Still open: which reference carries the 2 to 4 mrad low-band error, the Vicon (marker model) or the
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
- L7 ruled a finding (2026-12-20, top entry); the T8 remainder stays open.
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
- Recorded as post hoc diagnostic values (l2_chunk_*, l2_scale_sv), not checks. L2 stays failed as written; ruled a
  finding (2026-12-20, top entry).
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

## 2026-12-22 review: statements corrected in the text (no code, check or result changed)

- "A spline written in the Handbook's convention gives the same curve but a rate in the other frame" was wrong. The
  Handbook stores T_sw and perturbs in the sensor frame (pdf p. 87, footnote 3). With R_BW = R_WB^T, differentiating
  gives R_BW_dot = -hat(omega_B) R_BW: the same body-frame rate, with the sign turned. The text now shows this.
- "Above 5 Hz their difference is white at the expected level" was too strong. Amplitude of the Vicon-minus-ground-truth
  orientation relative to the 4th-difference white level, x, y, z: 5 to 10 Hz 0.98, 1.51, 1.17; 10 to 15 Hz 1.01, 1.38,
  1.11; 15 to 25 Hz 1.17, 1.32, 1.28; 25 to 35 Hz 1.05, 1.17, 1.14; 35 to 50 Hz 1.00, 1.06, 1.05. The 4th difference weights
  the top of the band, so it reads low. This is the size of the L5 ratio at short spacings (1.22 at 0.02 s).
- Exercise 4 said the rotation Q is 9 % short; a rotation cannot be. It is the unconstrained fit A.
- "Inside the vibration" compared one axis (1.7 m/s^2) with a 3-axis RMS (1.65). Reworded.
- "A spline has no such term" (motion prior) contradicted the paragraph on Furgale et al.; both forms can carry one.
- Test on the open T8 remainder, not yet in any script of the course: ground-truth poses, spline at 0.05 s, residual below
  5 Hz, constant mean removed: 0.121 m/s^2, and 0.123 below 1 Hz, so it is slow, not a loss of the spline. Fitting b_a plus
  a constant world-frame vector delta (r = b_a + R^T delta) gives a horizontal delta of 0.538 deg of tilt and leaves 0.088.
  Fitted on one half and scored on the other: 0.142 -> 0.103 and 0.108 -> 0.081. The 0.54 deg tilt was already in the L7
  budget (a_tilt_term). What is left is a slow drift, mainly on x and z; still no cause.

## 2026-12-23 the L7 remainder: half of it is a constant tilt (review item 3; values added, no check or threshold changed)

- "No cause found yet" was wrong in the text. The fit of the 2026-12-22 entry is now in `validate.py` as the values `rem_*`: spline with
  0.05 s knots on every second ground-truth pose, residual below 5 Hz, r = b + R_WB^T delta, constant part removed from every RMS.
- Smoke (40 s): 0.139 to 0.093 m/s^2, tilt 0.64 deg, but fitted on one half and scored on the other the gain is small (0.104 to 0.101
  and 0.099 to 0.091): 20 s of this flight do not turn enough to separate b from delta. The transfer has to be read on the full flight.
- Prediction for the full run, from the review's numbers: 0.121 to 0.088 m/s^2, tilt 0.54 deg, 0.142 to 0.103 and 0.108 to 0.081;
  every existing value unchanged. If the transfer fails there too, the text has to withdraw "constant".
- Full run: 0.116 to 0.079 m/s^2, tilt 0.54 deg, 53 % of the variance; first half to second 0.097 to 0.074, second to first 0.129 to
  0.088. The transfer holds. The sizes are a few per cent below the review's, which had other knots at the ends. No existing value changed.
- After that run the value for the band below 1 Hz (0.119, above the 0.116 it is a part of) was found to come from `sosfiltfilt` at the
  two ends of the record: 3 s away from them it is 0.111 of 0.113 m/s^2. It is now a share of the variance, `rem_slow_pct`, without those
  ends, and the full run was repeated.
