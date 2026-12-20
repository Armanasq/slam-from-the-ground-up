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

## 2026-12-20 owner's ruling: S1 retired and replaced by S1r (PASS); B1 left open, no replacement registered

- Ruling (Arman, 2026-12-20): S1 retired (its bound was not derived; the gap is GTSAM's first-order tangent
  integration, PS1); B1 retired, to be replaced by a check on windows chosen by the ground-truth rate with a bound
  that carries the Allan estimate's own relative error. Recorded in `decisions.json`; `results.json` keeps S1 and B1
  as measured.
- S1r, written before its first run (docstring): 1 s segments starting 2.5 s after each of S1's, never integrated
  before; every sample split into 2 and 4 sub-steps; |e(h)/e(h/2) - 2| <= 2 w_max h and |e(h/2)/e(h/4) - 2| <= w_max h.
  Smoke (V2_01, 21 segments): PASS, ratios 1.9997 to 2.0003. Full (64 segments): PASS, ratios 1.9989 to 2.0016 and
  1.9995 to 2.0008 against tolerances from 0.0035; the gap at h reaches 1.4e-4 rad.
- B1r was not registered. Answerability, computed 2026-12-20 from window counts and bounds only (the gyroscope mean
  minus the bias was not computed): the five ground windows are the only still data in V2_01 to V2_03 and all five
  showed the failure. Tiling the rest of the three sequences into 1.5 s and 3 s windows outside them, 2 to 7 windows
  per sequence have a ground-truth rate below u on every axis, all in flight, and on those the bound
  3 u (1 + 3 e) + |w_gt| + Earth rate is 1.1 to 22 times the ground-truth bias norm: a gyroscope with no bias
  correction would pass. Not answerable on the data held; B1 stays open (no ruling in `decisions.json`, which needs a
  replacement for a retired check). Other still data (EuRoC MH or V1 ground segments) would make it answerable.
- Self-reported for review: none of the above changed an existing check or threshold. Cost: about 30 minutes.
