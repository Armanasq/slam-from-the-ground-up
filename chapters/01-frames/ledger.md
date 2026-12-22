# Ledger, chapter 01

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

## 2026-12-20 K4: retired by the owner, replaced by K4r (PASS)

- Ruling (owner, 2026-12-20, decisions.json): K4 retired. Its gyro gate sat below the parked vehicle's vibration and
  its 1 deg bound was guessed, not measured.
- K4r, written into validate.py before it ran: EuRoC V2_02_medium and V2_03_difficult (not read by this chapter
  before), still = ground-truth speed < 0.02 m/s, first 2 s of still rows, at least 200 samples; bound = 95th
  percentile of that sequence's 0.5 s motion-compensated block angles (and of the block norm differences for |a|);
  the conjugate quaternion must miss by more than the angle bound.
- Result (smoke and full identical; EuRoC is not cut in the smoke run): V2_02 397 samples, 0.788 deg against 1.259,
  |a| 9.826 against 9.81 +- 0.192, conjugate 144.2 deg; V2_03 400 samples, 0.640 deg against 1.279, |a| 9.820
  against 9.81 +- 0.238, conjugate 147.8 deg. PASS.
- The DIAG block code was moved into a function `blocks` for reuse; the V2_01 diagnostic values are unchanged
  (diffed against the previous results.json).

## 2026-12-22 review: claim of independence corrected (no code or result changed)

- The gravity section said that agreement is evidence from a second sensor because "the IMU never sees the Vicon
  system". EuRoC's `state_groundtruth_estimate0/sensor.yaml` says the ground truth is the "nonlinear least-squares
  batch solution over the Vicon pose and IMU measurements". The accelerometer therefore helped set the orientation, and
  its bias comes from the same solution. The convention test stands (a misread quaternion misses by over 140 deg); the
  small angle is not an accuracy figure. Review run on raw `vicon0` poses with T_BS, same still windows: 2.2 deg
  (V2_01), 2.4 (V2_02), 2.4 (V2_03) against 0.9, 0.8, 0.6 for the fused ground truth.
- "Only a second sensor settles the rest" of the quaternion choices was too strong. Hamilton local-to-global and JPL
  global-to-local have the same four numbers and give the same matrix, so no single-pose test separates them.
