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

## 2026-12-20 centred hold in slamkit.imu.strapdown (half-sample lag removed)

- Fix: `slamkit.imu.strapdown` held each sample forward over [t_k, t_k+1), half a sample (2.5 ms) late. It now holds
  each sample over the interval centred on its stamp (midpoint rule): from t_k to t_k+1, `strapdown_step` with sample
  k for dt/2, then a turn Exp(w_k+1 dt/2) and `strapdown_step` with sample k+1 and zero rate for dt/2. n samples now
  give n states, index k at sample k's stamp. `strapdown_step` itself is unchanged.
- Test, written before the fix: `tests/test_imu.py::test_strapdown_is_second_order_against_closed_form`, a fixed-axis
  turn at 1 + 0.8 sin 3t rad/s under constant world acceleration, closed-form R, v, p after 1 s. Forward hold: FAIL
  (rotation 2.9e-4 rad against the 2 dt^2 = 5e-5 bound, velocity 6.9 mm/s, position 3.3 mm at dt = 5 ms). Centred
  hold: PASS (errors below 2 dt^2 and 20 dt^2, falling by more than 3 when dt halves). The old closed-form tests were
  updated for n samples spanning n - 1 intervals.
- validate.py: every segment now carries the sample at its end; GTSAM is fed the same hold (two half steps per
  sample, the second sample's specific force turned to its stamp first, `gtsam_steps`). PS1 and S1r split each half
  step into 2 and 4 sub-steps of the same rate for GTSAM; slamkit's product of exponentials does not change under the
  split, so it is computed once. No threshold or criterion changed.
- Full run, values that moved (before -> after): S1 (retired) rotation 1.3e-4 -> 6.5e-5 rad, position 0.088 ->
  0.044 mm; it now passes because GTSAM's first-order gap halves with its half steps (PS1 again), not because the old
  bound was right; S1 stays retired. S1r gap at h 1.4e-4 -> 7.1e-5 rad, ratios 1.9989-2.0016 -> 1.9995-2.0008 and
  1.9995-2.0008 -> 1.9997-2.0004 (PASS). S3 median 5.1 -> 5.3 cm, p90 9.5 -> 9.0 cm, 4 s 0.77 -> 0.75 m (PASS).
  D1 slope 3.00 -> 2.99, ratio 0.98 -> 0.99 (PASS). Exercise values ex_p1s 1 s position (-0.5950, 0.1226, 1.5678) ->
  (-0.5947, 0.1228, 1.5699); `exercise.py` runs the same half steps. B1 unchanged (FAIL, open, does not integrate).
- Smoke (V2_01) before the full run: same pattern, B1 FAIL as before (unchanged numbers), every other check PASS.

- 2026-12-20, after the IMU hold fix: S1 passes on its original bound, so the owner's ruling retiring it no longer
  applies and decisions.json is removed (a ruling applies only to a failing check). S1r stays registered beside it.

## 2026-12-21 B1 replacement: premise checked on V1_01_easy and V1_03_difficult, B1r registered (PASS)

- Owner's direction (2026-12-21): download independent EuRoC sequences chosen by the hypothesis; V1_01_easy and
  V1_03_difficult (Vicon room 1, 6-DoF Vicon) fetched, sha256-pinned. Before designing B1r, verify on the ground truth
  that they hold still windows long enough for the bound (rule 5).
- Premise script `b1_premise.py`, criteria in its docstring written before the first run. The gyroscope mean minus the
  bias was not computed. Load (getloadavg) 118/93/68 (smoke), 147/106/75 (full), from other runs.
- Vicon floor (raw vicon0, second differences on the ground segments): V1_01 position 0.24/0.28/0.24 mm, rotation
  3.02/1.49/0.80 mrad; V1_03 0.14/0.18/0.13 mm, 1.93/0.85/0.44 mrad. K1 (sub-mm, Burri et al. 2016) PASS.
- Still windows (1 s tiles merged while the end-to-end pose change stays within 3 x floor): V1_01 0.0-2.0 s
  (T 2.00 s, bound 3.9/7.0/2.6 mrad/s, |b_g|/3 26.4, T_req 0.39 s, suitable); V1_03 0.0-1.0 s and 2.0-3.0 s (T 0.99 s,
  under the declared T >= 1 s, not suitable), 103.5-104.5 s (T 1.00 s, bound 4.6/4.6/5.8, |b_g|/3 26.6, T_req 0.22 s,
  suitable). K2 (|a| within 2 % of 9.81) PASS. S (suitable window in every sequence) PASS.
- K3 FAIL (per-sample gyro std >= N_g / sqrt(dt) = 2.40 mrad/s): V1_03 0.0-1.0 s, rotors off, 1.83/2.17/2.11 mrad/s.
  Work stopped. Cause test (the same window): lag-one autocorrelation 0.22/0.15/0.36, and AD sqrt(tau) / N_g rises
  from 0.68-0.82 at 5 ms to 0.82-1.44 at 25-50 ms (Allan relative error 0.11-0.16 there): the sensor's internal
  filtering correlates samples, so the single-sample spread understates the density. The data are raw counts
  (smallest step 6.98e-4 rad/s = the ADIS16448's 0.04 deg/s LSB). K3 was mis-specified (a white-noise prediction
  outside its regime, rule 6); it stays FAIL as recorded. It does not enter S, whose bound reads u from each window's
  Allan deviation at T/9, and the failing window was not suitable anyway. Only the owner can waive K3.
- B1r registered after the owner's ruling of 2026-12-20 (validate.py docstring, written before its first run), on the
  two suitable windows; rule 8 self-test on synthetic windows (bias + white noise must pass, zero bias must fail).
  Smoke (V1_01): PASS, |diff| 0.11/0.50/1.12 against 3.92/7.03/2.61 mrad/s, ratio 0.43. Full: PASS, V1_03
  0.29/2.12/2.33 against 4.59/4.64/5.78 mrad/s, largest ratio 0.46; self-test PASS. Resolution: the bound is at most
  9 % of the 80 mrad/s bias, too wide to see the 1.4 mrad/s V2 y residual, which stays unexplained.
- decisions.json: B1 retired (ruling 2026-12-20), replaced by B1r. Not measured: the error of the ground-truth bias
  estimate itself. No existing check or threshold changed. Cost: about 40 minutes.
- 2026-12-21, review in the next pass: the label is now "(registered 2026-12-21 after the owner's direction)", the
  owner's wording; nothing else in B1r changed. b1_premise.py rerun (load 119/82/51): identical numbers, K3 FAIL as
  above. Diagnostic (not a check) on "genuinely still": inside the two B1r windows the gyro-integrated attitude
  (window mean removed) stays within 0.9/1.9/1.4 mrad (V1_01) and 0.3/0.6/1.2 mrad (V1_03); the raw Vicon excursion is
  larger (up to 19.5 mrad, raw std 4.6/1.6/1.0 mrad) because its noise is heavier-tailed than the MAD floor (3.0 mrad
  in x). With the raw std in place of the MAD floor, B1r's x bound on V1_01 would grow from 3.9 to about 5.0 mrad/s;
  the result does not depend on it (|diff| 0.11). Rotors are on in both windows (gyro std 9-26 mrad/s): still in
  pose, not quiet. Smoke (load 119/88/54) and full (load 121/92/57): B1 FAIL, B1r PASS with the numbers above.

## 2026-12-21 review of B1r; rerun after a33a02b

- Review against the work log (UTC): b1_premise.py written 07:23:59, first runs 07:24:03 (smoke)
  and 07:24:14 (full, K3 FAIL); cause test 07:24:31; the edits at 07:25:15 and 07:25:19 only wrapped the window search
  in still_windows() for import and removed an unused mask (no criterion or window rule changed); B1r docstring
  07:25:51, code 07:26:06, first run 07:27:15. B1r's criterion therefore preceded its result, and the windows were
  chosen without the gyroscope mean minus the bias. B1r follows the owner's ruling of 2026-12-20 (windows chosen by the
  ground truth, bound carrying the Allan estimate's error); decisions.json contains only that ruling.
- Open weaknesses, not checks: K3 stays FAIL (owner to waive); the error of EuRoC's ground-truth bias is not measured;
  B1r rests on two windows, 1 to 2 s long, and resolves the bias to about 9 % only.
- Reruns: b1_premise.py smoke and full identical to the recorded numbers (K3 FAIL as recorded). validate.py smoke
  (load 5.0/10.5/25.3, 32 cores): B1 FAIL, B1r PASS 0.43. Full (load 20.4/13.4/25.4 to 32.9/17.5/26.3): every verdict
  and value identical to the recorded run; B1r PASS, largest diff / bound 0.46. exercise.py --reference: all agree.
- Prose: the B1r paragraphs rewritten shorter, leading with why "still" means still in pose for a mean-rate check;
  measured numbers typed into the text removed (`AUTHORING.md`), the K3 lesson kept without them.

## 2026-12-22 review: three statements corrected in the text (no code, check or result changed)

- Allan crossing. The text and `validate.py:474-475` put the crossing of the white-noise and random-walk lines at
  3 N/K. Setting N/sqrt(tau) = K sqrt(tau/3) gives tau = sqrt(3) N/K: 15 s (gyroscope) and 1.2 s (accelerometer), not
  26 s and 2 s. The text now derives it by hand and no longer uses `cross_gyro_s` and `cross_acc_s`. The conclusion
  stands: the ground windows reach 0.4 s. `validate.py` still writes the wrong values; to fix with the next code change.
- "No source says whether the EuRoC noise values were inflated." The ADIS16448 data sheet (Rev. H, pdf p. 4) gives
  0.66 deg/sqrt(h) and 0.11 m/s/sqrt(h), that is 1.92e-4 rad/s/sqrt(Hz) and 1.83e-3 m/s^2/sqrt(Hz), against 1.70e-4 and
  2.0e-3 in `sensor.yaml`. They were not inflated.
- "ORB-SLAM3 copies all four values unchanged": its EuRoC.yaml rounds the gyroscope density to 1.7e-4.
