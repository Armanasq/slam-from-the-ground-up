## Chapter 32: consistency and uncertainty

### Development, before validate.py existed (declared in its docstring)

D1. Scratch prototypes of the linear filter (`scratch/ch32-work/proto_kf.py`, `proto_white.py`) chose the constants
of K1 to K5. A bias of 0.05 m/s^2 drawn per run moved the expected NEES only from 2 to 2.05, so the spread was raised
to 0.5 m/s^2. At that size a white-noise q tuned on the NEES kept the NEES profile inside the 32-run band, so K5 tests
the innovations instead of the NEES profile. Closed.

### Smoke run 1 (2026-12-18): FAIL, H1 and L4; then a crash in G1

H1. What failed: the lower end of the 95 % band on the mean of three 2-dof NEES values came out 0.4124; the check
asked for 0.4122 to 1e-4. Test that found the cause (`scratch/ch32-fail/t_smoke1.py`): the closed-form CDF of
chi2(6), 1 - e^(-x/2)(1 + x/2 + x^2/8), is 0.02499 at 3 x 0.4124 and 0.02496 at 3 x 0.4122. The library was right
and the number in the check was a slip of arithmetic (1.2373 / 3 is 0.41245, not 0.4122). The check stays FAIL as written;
H1b (post hoc) records the closed-form CDF at both ends of the band. Status: open.

L4. What failed: with every factor entered twice the NEES of the last keyframe was 1.999942 times the single-entry
value, not 2 to 1e-6. Test (`scratch/ch32-fail/t_l4.py`): the variance ratio of the last keyframe is 1.9999423
with the prior on keyframe 0 entered once and 2.0000000 with it entered twice. The check doubled every edge but
kept the 1 mm prior single, so H did not double; the criterion's algebra was wrong, not the graph. The check stays
FAIL; L4b (post hoc) doubles the prior as well. Status: open.

G1, crash. `consistency.marginals` raised "block 454 is not on the factor's pattern" before G1 was evaluated. Test
(`scratch/ch32-fail/t_smoke1.py`): keyframe 454, the last, is seen by one odometry factor with a diagonal noise
model, and its 6 x 6 block of H holds four exact zeros; SuperLU stores no entry where the value is zero, so two
entries of that block lie off the factor's pattern. The recursion never needs them, so cov_from_factor itself was
right. Fix: `marginals` computes off-pattern entries with the same row recursion (Kaess and Dellaert, pdf p. 3 say such
entries "can easily be calculated"), `off_pattern`; a regression test with a zero inside a block was added. The
block then equals the dense inverse to 4e-13. No check or threshold changed. Status: fixed (a crash of the
instrument, not a failed check).

### Smoke run 2 (2026-12-18): H1 and L4 fail as in run 1; a crash before G2

G2, crash. `cov_from_factor` raised "row 11: an entry it needs is off the pattern" on the Hessian built with GTSAM's
Jacobian (exact=False). Test (`scratch/ch32-fail/t_smoke2.py`): that Hessian has 404 exact zeros inside its
diagonal blocks (the Jacobians are -Ad and I, whitened by diagonal noise), against 10 for the exact one, and SuperLU's
factor has the same 40089 entries as the nonzeros of numpy's dense Cholesky factor. The factor's pattern is the
numerical one, not the symbolic fill, so the clique property the recursion relies on has holes. Fix: when an entry a
row needs is missing, `cov_from_factor` computes it with `off_pattern` (the same row recursion). After the fix
(`t_smoke2b.py`) every keyframe's marginal equals the dense inverse to 1.4e-11 for both Hessians; 990 entries come from
the fallback with exact=False and 4 with exact=True. No check or threshold changed. Status: fixed (a crash of the
instrument).

### Smoke run 3 (2026-12-18): H1 and L4 as before; E1 and E2 fail on EuRoC

E2. What failed: the mean velocity NEES of chapter 20's FEJ MSCKF at the six samples of the smoke run (V2_01, first
600 frames) was 21.8, against a band of [1.37, 5.25]; over every frame after the first 2 s it averages 107. Tests
(`scratch/ch32-fail/t_e2.py`, `t_e2b.py`), cheapest first:
- the pairing: the ground truth starts 1.225 s after the first camera frame, so frames before it were paired with
  its first sample. Only the alignment used those frames; aligning on properly paired frames gives the same NEES
  (107.3). Not the cause
- the clock: shifting the ground truth by -0.10 to +0.10 s in 0.02 s steps, the velocity error RMS is smallest at 0
  (21.0 mm/s; 23.7 and 24.6 at -0.02 and +0.02). Not a clock offset
- the reference: EuRoC's ground-truth velocity differs from the central difference of its own positions by 4.2,
  3.2 and 2.8 mm/s RMS per axis, the same size as the filter's median sigma (4.3, 4.4, 2.9 mm/s). The reference is
  not much better than the filter claims to be, which can account for a NEES of about twice the dimension, not 35 times
- the filter: the error RMS is 12.9, 25.4 and 22.7 mm/s per axis, three to eight times the filter's sigma. Re-running
  the same 600 frames with one noise of the model scaled at a time: pixel sigma x2 gives NEES 71.6, white IMU noise x2
  gives 52.5, all noise x2 gives 28.8, and the bias random walks x10 give 16.4, while the error RMS stays within a few
  mm/s in every variant. The covariance, not the estimate, is what changes, and the bias model moves it most
- Cause: the filter is overconfident in velocity. Of the noises tried, its bias model (sensor.yaml's random-walk
  densities; chapter 20 calls its accelerometer-bias prior provisional) moves the covariance most, so it is the
  largest share found; the reference's own velocity noise adds a smaller one. The variants were not combined, so the
  shares are not separated exactly. No variant is used by any check, and E2 is not changed. Status:
  open, the failure the chapter shows on real data

E1. What failed: the lag-5 s correlation of the whitened vertical velocity error was +0.30, at the limit of 0.3 (x
and y +0.04 and +0.06), on the smoke run's 28 s after the first 2 s.
- A first test (`scratch/ch32-fail/t_e2bc.py`) blamed nearest-sample pairing of the ground truth. That test was
  wrong twice, and this entry corrects it: it used a lag of 100 frames, which is 10 s because the tracks run at
  10 Hz, not 5 s; and every camera time after the ground truth starts falls exactly on a ground-truth sample
  (`t_e1.py`), so interpolating changes nothing (the full run's post hoc e_interp values equal the pre-registered ones)
- Test that found the cause (`t_e1b.py`): the full run's record cut into 28 s pieces every 14 s gives lag-5 s
  correlations from -0.38 to +0.30 per axis (the first piece is the smoke's +0.30 for z), while the whole 110 s gives
  -0.02, +0.08 and -0.06. On 28 s the statistic spreads by about +-0.3, so the smoke's value was a draw from that
  spread and the 0.3 limit cannot be judged on a record that short
- E1 is unchanged and passes in the full run. Status: closed by the full run (the smoke's record is too short for this
  check, which the smoke definition in the script does not say)

### Full run 1 (2026-12-18)

H1 and L4 fail as in the smoke runs (causes above). E1 passes on the whole record. E2 fails: the mean velocity NEES of
the 23 samples is 131.9 against [2.08, 4.08]; per axis the error RMS is 16.8, 22.3 and 39.2 mm/s against median
filter sigmas of 3.8, 4.0 and 2.6 mm/s. The cause found in smoke run 3 holds: a post hoc run of the full sequence with
both bias random walks x10 (no check reads it) gives a mean NEES of 9.8 at the same samples, an error RMS of 17.0 mm/s
against 27.8, and a median sigma of 7.1 mm/s against 3.6. The bias model is the largest share; the run is still above
the band, and the reference's own velocity noise (4.2, 3.2, 2.8 mm/s RMS against its position derivative) is of the
same size as the filter's sigma. Status: open, the failure the chapter shows.

### Smoke run 4 and full run 2 (2026-12-18)

Re-run after the post hoc values were added to the script (no check, threshold or model setting changed). Smoke 4
repeats smoke 3 (H1, L4, E1, E2 fail with the causes above). Full run 2 repeats full run 1 check by check: H1, L4 and
E2 fail, E1 passes, no warnings, 6.0 min. Hours on the E2 and E1 diagnoses: about 1.5. The E2 failure was detectable
at the first smoke run; it is a finding about chapter 20's filter, not a defect of this chapter's test.

### Fixes of H1 and L4 (2026-12-20)

H1. Root cause (entry for smoke run 1): the lower bound 0.4122 was retyped from a slip of arithmetic; the bound is
chi2.ppf(0.025, 6) / 3 = 1.2373 / 3 = 0.41245, and the closed-form CDF there is 0.025 (H1b, 2.4e-16). Fix: H1
computes the bound with scipy instead of the retyped number; tolerance 1e-4 unchanged. Outcome: PASS in smoke and
full run (band [0.4124, 4.8165]). The chapter text no longer reports H1 as failed. Status: fixed.

L4. Root cause (entry for smoke run 1, test `t_l4.py`): the check states every factor is entered twice, but the code
doubled the edges and kept the prior on keyframe 0 single, so H did not double (ratio 1.999942). Fix: L4 stacks the
whole Jacobian twice, prior included, as the check states; tolerance 1e-6 unchanged. Outcome: PASS in smoke and full
run (estimate moved 2.5e-11 m; NEES ratio 1.9999999998 to 2.0000000002). L4 now computes what L4b does.

Smoke run 5 and full run 3: no other check changed outcome (smoke fails E1 and E2, full fails E2, as before; no
warnings). Load average at the start: smoke (8.3, 20.1, 42.5), full (28.1, 25.3, 42.6). Status: fixed.

## 2026-12-20 rerun after the slamfoundry IMU hold and marginalisation fixes (chapter 20's ledger)

- Cause: `slamfoundry.imu`, `preint` and `vio` now hold each IMU sample over the interval centred on its stamp (it was
  held half a sample late), the MSCKF propagates in two half steps, and chapter 20's window marginalises continuing
  tracks exactly instead of counting them twice. This chapter's code and thresholds are unchanged.
- Smoke (load 13.9): same outcomes as before (E1, E2 FAIL as before; all others PASS). Full (load 29.7, 8.8 min):
  same outcomes; E2 stays FAIL. Values that moved, before -> after:
  M1 pose 6.42 -> 6.61, velocity 2.65 -> 3.20 (PASS); M2 pose 82.81 -> 95.30, velocity 38.66 -> 37.66 (PASS);
  M3 pose 1.80 -> 1.93, velocity 0.72 -> 0.80 (PASS); R1 ATE 118.43 -> 174.00 mm, equal to chapter 20's new value
  (PASS); E1 lag-5 s correlations -0.02/+0.08/-0.06 -> -0.01/+0.07/-0.10 (PASS); E2 mean velocity NEES 131.86 ->
  139.27, band [2.08, 4.08] (FAIL); e_ate_mm 118.4 -> 174.0; 10x-noise run mean 9.84 -> 8.24. Timings (e_sec,
  g_t_*) were taken at a different load and are not comparable.
- Prose: the double-counting paragraph no longer says chapter 20 re-creates continuing tracks (it did until this fix).

## 2026-12-22 Text errors found in the review (corrected; no check, code or result changed)

- Stale after the 20 December rerun: the text and exercise 6 said the x10 bias random walks moved the covariance and
  barely the error. True of the first 600 frames; on the whole sequence the error RMS goes 32.2 -> 16.4 mm/s while
  the median sigma goes 3.7 -> 7.1 mm/s. Both move by a factor of two.
- 174.0 mm of ATE was called "a good result". OpenVINS's stereo filter reports 53 mm on V2_01 (its Table II), and none
  of the 13 entries there is above 144 mm. The sentence was written when the value was 118 mm.
- Three Barfoot citations gave printed pages for PDF pages: 192, 193, 195 are PDF 212, 213, 215.
- "An error of 20 % in variance would pass both unseen": a true variance 1.2 times the reported one is caught with
  probability 0.27 (simulator, velocity) and 0.21 (EuRoC). Now "about three times in four".
- E2, extra diagnosis (no check reads it; `job_euroc` rerun, same settings, NEES 139.5): the world alignment is not the
  cause. Aligning over the whole run gives 137.1, yaw only 139.3, and the speed error, which needs no alignment, has a
  1-dof NEES of 40 (error RMS 34 mm/s, speeds above 0.1 m/s).

## 2026-12-23 E2's cause corrected: the accelerometer's white noise, not mainly the bias walks

- Diagnosis: `docs/msckf-diagnosis.md`, scripts in `docs/msckf_diag/`. The entry of 2026-12-18 compared
  white IMU noise x2 with bias walks x10 and concluded that the bias model moves the covariance most. The factors differ, so the
  ranking was not supported, and 600 frames hid that the estimate moves too.
- Repeated from the raw images with this chapter's `job_euroc` by someone other than the diagnosis's author (sheet, accelerometer white
  noise x10, bias walks x10): ATE V2_01 174.0, 46.4, 55.8 mm; V2_02 79.5, 54.6, 57.4 mm. Velocity NEES falls from above 100 to 4 or 5 and
  to about 14 (another sample grid and alignment than E2's, so the values are not E2's).
- Ruled out by the diagnosis: the filter's equations (32 simulated flights inside the band), the pixels, the V2 stereo calibration, the time
  offset, gate, window length and start.
- V1_03_difficult was opened once for it, with three predictions registered first; all held (NEES 85 to 6.5, ATE 76 to 68 mm). It is
  no longer an unseen flight for questions about IMU noise.
- Lab: a post hoc run with only the accelerometer density x10 (`ea_*`), and the ATE of both post hoc runs. E2 keeps its criterion and its
  FAIL; no default of `slamfoundry` changed. Prediction: `ea_ate_mm` 46.4, `e10_ate_mm` 55.8, every existing value unchanged.
- Open: the physical source; NEES still 1.3 to 2 times too high on V2_02, MH_03 and V1_03; a first update from chapter 20's loose start
  that is overconfident even in simulation.
- Smoke, then full run (2026-12-23): `ea_ate_mm` 46.4 and `e10_ate_mm` 55.8 as predicted; `ea_mean` 2.89, inside E2's band [2.08, 4.08] (I had
  written "above its band" before the run; corrected). E2 with the sheet's noise 139.27, FAIL as before. Nothing else changed but timings.

## 2026-12-24 full run after the repair of `vio.triangulate`, and the density found from the innovations

- Full run: no verdict changed (E2 fails as before, 139.27). Simulated NEES moved by at most 3 %: M1 pose 6.61 -> 6.44, velocity 3.20 -> 3.17.
- New section and figure from `noise_found.py`, which reads the runs of `docs/msckf_diag/likelihood.py`. Criteria L0 to L2 and R1 to R3 are in that script. L0, L1, R1, R2 PASS; **L2 FAIL** (simulation at the
  sheet's noise) and **R3 FAIL** (V2_03). The author waived the stop that L2's failure called for; both checks stay failed. The default noise of `slamfoundry` is unchanged.

## 2026-12-24 V2_03 with the brightness corrected in the tracker

- `docs/msckf_diag/brightness.py`, step 13 of the diagnosis. Final version: F1 PASS on V2_03, **F2 FAIL** on MH_01 (+28.8 %, limit 20 %), which six new tracking runs show to be chance (+6 % in the median, sd 13.5 %).
- Corrected: the text read a meaning into V1_01's larger error (42 to 46 mm). One tracking run cannot carry that.
- The R3 failure of the entry above stands. No default of `slamfoundry` changed, and no value of the lab.
