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
