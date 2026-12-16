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
