# Why the MSCKF of chapter 20 is overconfident: the diagnosis

Started 2026-12-22.

Scripts: `docs/msckf_diag/`. V1_02 is never read; V1_03 is read once, only to confirm a final result.

## Decision tree, written before the runs

NEES here is that of chapter 32: velocity, 3 dof, samples 5 s apart from 2 s after the start (d = 3).

| Step | Run | filter equations wrong | real-data model wrong | reference or comparison wrong |
|---|---|---|---|---|
| 1 | `vio.simulate`, 32 seeds, default noise | NEES outside band | inside | inside |
| 2 | published table read against our score (sequence, alignment, trajectory, sensors) | same protocol, we are worse | same | protocols differ |
| 3 | same filter on MH_01, MH_03, V1_01 and V2_01, V2_02 | bad on all | bad where the model is wrong | bad on all |
| 4 | per-feature NIS on real data and in simulation | off in both | off on real only | normal in both |
| 5 | one change at a time on real data: pixel sigma, IMU noise, gate, window length, bias start, time offset, extrinsics as states | no single one helps | one helps | none helps, speed NEES stays |
| 6 | simulation with the suspected model error injected | no | reproduces size and signature | no |

## Fact found while reading (before any filter run)

`vo.stereo_row_offset` over 12 frames per sequence, factory calibration, same `sensor.yaml` in every sequence:
MH_01 +0.0 to +0.15 px, MH_03 -0.05 to +0.07, V1_01 -0.04 to -0.14, V2_01 -1.61 to -1.83, V2_02 -1.61 to -1.94.
So the cameras of the V2 recordings are not where the shared calibration puts them (about 0.22 deg about the baseline),
and those of MH and V1 are. Chapters 20 and 32 use V2 only. Prediction if the extrinsics are the cause (E): the
filter is near its published accuracy on MH_01, MH_03, V1_01 and bad on V2; with the extrinsics as filter states the V2
error and NEES fall and the MH and V1 ones do not; the estimated corrections agree between V2_01 and V2_02. If it is not
the cause, V1 and MH are as bad as V2.

A separate measurement gave the same offset (0.215 deg pitch, 0.024 deg roll between cam0 and cam1), and its effect in chapter 10: stereo VO on V2_01 goes from 0.118 to 0.0675 m when it is corrected. Open:
which camera moved relative to the IMU, and whether the filter uses cam1. By reading: it does, through u_R (`vio.project`);
v_R is never used. A pitch d between the cameras changes u_R by f x y d, up to about 0.65 px near a corner (first order), so
both the right camera (states c) and the left camera to the IMU (states a) can do harm. Runs with each group alone separate
them. No prediction is made on which one.

## Smoke test: PASS (criteria in `smoke.py`)

(1) harness equals `vio.run_msckf` on 30 s of V2_01 to 7.7e-14 m; (2) full V2_01: 174.0 mm and NEES 139.27, the published
values of chapters 20 and 32; (3) an injected camera-to-IMU rotation of (4, -3, 2) mrad is recovered as (3.4, -2.8, 1.4),
sigma about 0.7. Seen there: on V2_01 the median feature NIS is 0.15 of its expected median while its mean is 1.75 per dof
(8.7 % gated): most pixels are better than 1 px and a few are much worse.

## Step 2: the published comparison

Geneva 2020 (pdf p. 6, Table II): means of ten runs, V2_01 / V2_02 / V1_01: stereo OpenVINS VIO 53 / 48 / 61 mm, S-MSCKF
(the closest relative: stereo MSCKF without SLAM features) 83 / 164 / 86 mm. The alignment mode is not stated in the paper.
Its authors' configuration (src_survey/open_vins, config/euroc_mav) has our factory extrinsics, our four IMU densities,
1 px, a 95 % gate and 11 clones, but estimates extrinsics, intrinsics and time offset online (priors 5 mrad, 15 mm, 10 ms:
State.cpp:150-163) and tracks at 20 Hz. The paper's NEES (Table I, about 2 of 3) is from simulation only. There is no
published real-data NEES for any of these systems, so "46 times too high" is against theory, not against a publication.

## Step 3: chapter 20's filter, unchanged, on five sequences

ATE SE(3) mm (yaw only) | velocity NEES (3 dof) after SE(3) position alignment | speed NEES (1 dof):
V2_01 174.0 (205.1) | 186 | 40; V2_02 79.5 (83.3) | 86 | 43; V1_01 41.9 (42.7) | 58 | 23; MH_01 104.8 (106.1) | 71 | 25;
MH_03 176.0 (176.1) | 97 | 32. (MH is not in Table II.)
Outcome: accuracy on V1_01 is better than the published 61 mm; on V2_01 it is 3.3 times worse, on V2_02 1.7 times (and
better than S-MSCKF). Overconfidence is present on every sequence, with or without a calibration mismatch: speed NEES 23 to
43. So these are two symptoms. Calibration can be the main cause of the first; it cannot be the main cause of the second.

`errs.py` on the step 3 runs: a time offset, a rotation, a lever arm and a scale fitted together to the body-frame velocity
error explain 1 to 8 % of it (22 % on V1_01, whose ground-truth orientation Geneva 2020, pdf p. 6, calls incorrect). The
ground truth's velocity integrates to its own positions within 1 to 3 mm/s (9 on MH_03), so the reference is not the
cause. The estimate's displacements over 0.5 to 2 s are wrong by the same size as its velocity. The error decorrelates in
about 1 s, the length of the clone window, on V1_01, MH_01, MH_03 and V2_02; on V2_01 it lasts 2 s or more.

## Step 4b, written before the run: swap one half of the data for a modelled one (`swap.py`)

- `syn1`: real IMU, synthetic pixels. Each real track keeps its frames and stereo flags; its landmark is triangulated from
  the ground-truth poses and re-projected with the assumed calibration plus 1 px white noise.
  If the IMU model or the filter on real motion is at fault: NEES stays far above the band. If the pixels are: near 3.
  The band for 23 samples of 3 dof is [2.08, 4.08], detectable factor 1.61; the ground truth's own 1 to 3 mm/s adds up to
  about 0.6 to the ratio at sigma 4 mm/s, so the bound for "the IMU half is fine" is a NEES below 6 (a factor 2).
- `synraw`: the same with the track's real residual against that projection minus nothing, i.e. real pixels but the error of
  each track shuffled in time (destroys the correlation along the track, keeps the tail).
- `synmad`: real pixels with only the tracks whose worst residual is below 2 px (uses the ground truth; a diagnosis, never a
  filter setting): removes the tail, keeps the correlation.

## Step 1: simulation, PASS (`simnees.py`, 32 flights of 60 s, seeds 700 to 731)

Band for 32 runs: d = 3 [2.21, 3.91], smallest detectable variance factor 1.48 (0.66 below); d = 6 [4.86, 7.26], 1.32 (0.75).
Velocity NEES at 20, 40, 60 s: 2.35, 2.71, 3.23 with chapter 20's simulation start, 2.69, 2.72, 2.89 with its EuRoC start;
pose 6.52, 6.69, 6.70 and 6.45, 6.45, 6.25. All inside. So the filter equations cannot carry a factor above 1.48 on this
motion; the real ratio is 20 to 60 per dof. Features gated: 5.2 % (nominal 5 %).
Side finding: about 1 track in 1000 has a diverged triangulation (`vio.triangulate`: Gauss-Newton with no damping or depth
check; a landmark at 1e6 m, or an NIS of 2785 per dof). The gate removes nearly all; to be tested on real tracks.

`swap.py stats`, real pixels against projections from the ground truth: robust sd 0.2 to 0.45 px, 0.2 to 1 % beyond 3 px,
lag-1 correlation along a track 0.62 to 0.70 (V2_02, MH_01). The filter assumes 1 px, white.

## Step 5a: calibration as filter states (OpenVINS's priors). Hypothesis E is refuted

All 11 states free, ATE SE(3) mm and velocity NEES, before -> after: V2_01 174.0 -> 184.4, 186 -> 181; V2_02 79.5 -> 77.0,
86 -> 79; V1_01 41.9 -> 52.7, 58 -> 55; MH_03 176.0 -> 168.1, 97 -> 99. The states do work: the pitch between the cameras comes
out at 2.7 mrad (V2_01) and 3.3 (V2_02) against 0.17 (V1_01) and -0.22 (MH_03), the fitted 3.75 and 0 of chapter 10, and
the time offset is 0.2 ms or less. The calibration error is real, the filter sees it, and it is not the cause of
the error or the overconfidence. My prediction for E was wrong for V2.

(Slip: for about two minutes from 23:09 the swap job ran beside the calibration job, 12 processes instead of 6, and its
workers were multi-threaded because scipy was imported before the thread cap. Stopped, capped, rerun alone.)

## Step 4b result: the pixels are not the cause, the IMU half is

Velocity NEES (SE(3) alignment) base -> `syn1` (ideal 1 px white pixels, start at the ground truth): V2_01 186 -> 173, V2_02
86 -> 138, MH_01 71 -> 67, MH_03 97 -> 83. ATE: V2_01 174 -> 293 mm, V2_02 79.5 -> 86. `synmad` (no track worse than 2 px): 147
and 104 on V2. With ideal pixels 23 % (V2_01) and 17 % (V2_02) of features fail the 95 % gate, against 5 % in simulation: the
propagated state disagrees with perfect images. This clears front end, outliers, pixel correlation, the start and (with
step 5a) the calibration as the main cause.

## Step 4c, written before the run: propagation only (`prop.py`)

Real IMU samples from the ground-truth state at t, ground-truth biases, no camera, over T = 0.1 to 1 s, using
`Filter.propagate_interval`. Statistic: velocity error minus its own straight-line fit over the span (removes an error of
tilt, of bias and of the start velocity), as a ratio to the same statistic on `vio.simulate` with modelled noise.
Known answer: that ratio is 1 on simulated data with other seeds. If the densities are right on real data: ratio near
1, up to the ground truth's own noise (reported at the shortest span). If the IMU noise in flight is larger: ratio well above 1,
growing or constant with T, and lower while the vehicle stands still.
Also measured: the sample-to-sample noise of the accelerometer and gyro (standing, flying) against the sheet's, and gaps
in the IMU stamps.

## Step 4c result: propagation alone is wrong by 4 to 8 sigma

Known answer PASS (ratio 0.99 to 1.02 on another simulated seed). Real over modelled standard deviation of the
detrended velocity error, per axis: over 0.5 s 3.1 to 5.9, over 1 s 4.4 to 8.4, on V2_01, V2_02, V1_01 and MH_01. In
variance that is about 10 to 70, the size of the NEES excess. No IMU sample is missing and every stamp is a ground-truth stamp.
Sample-to-sample accelerometer noise is 5 to 28 times the sheet's standing and 16 to 56 times flying (gyro 2 to 14 and
5 to 29).

## Step 4d, written before the run: deterministic or noise (`imumodel.py`)

Accelerometer alone: world acceleration error R_gt (a - b_a) + g against the ground truth's velocity increments over 0.1 s.
Fit on the first half, judged on the second: 3x3 accelerometer matrix (scale, misalignment), a time shift, a constant
bias. If deterministic: the held-out error falls by most of its variance. If noise: it does not, and the increments' error
spectrum is flat (variance of the sum over n windows grows as n).

## Step 4d result, and a correction to steps 4b and 4c

Known answer PASS (summed-error variance ratio 0.9 to 1.0 in simulation). On real data a bias, a 3x3 accelerometer matrix
and a time shift explain nothing held out (-18 % to +0.8 %): no fixed error of that kind. The 0.1 s velocity increments miss by
37 to 71 times the modelled variance; for 1 s sums 139 (MH_01) and 450 to 570 (V1, V2).

**Correction.** I took 4b and 4c as proof that the IMU half is at fault. They are not clean. `prop.py` shows the V2
ground-truth attitude and the gyro disagree by 1 to 2.7 mrad over 1 s (MH_01: 0.03 to 0.6). Part of that can be the
reference: 2 mrad is about 0.9 px at f = 436, so `syn1`'s "ideal" pixels carry a correlated error of the size of the
assumed noise, and 2 mrad of tilt is 20 mm/s^2 in 4c and 4d. V1 and V2 numbers of 4b to 4d are upper bounds. Only MH_01 is
nearly free of this, and there `syn1` leaves NEES at 67 against 71 with 9 % gated. The tests below do not project from the
ground-truth attitude.

## Step 5b and 7, written before the runs

- 7a `simreal`: the filter on a smooth trajectory fitted to the ground truth of each sequence, IMU and pixels synthesised from it
  with modelled noise (exact truth, real motion, real track geometry). NEES in band: the equations hold on real motion.
  Outside: the filter is at fault on such motion and all conclusions about noise fall.
- 5b, real data, one change each: pixel sigma, white IMU noise, bias walks, gate, window length, bias start.
- 7b OpenVINS itself (src_survey copy, built outside the source), its own EuRoC configuration, on the same images, scored by
  the same `score` with its own covariance. If its velocity NEES is also tens of times 3, the overconfidence belongs to
  the sheet's densities and not to our filter. If it is near 3, our filter or front end is at fault. ATE is compared on the
  same footing at the same time.

First 5b result, V2_01 (more running): white IMU noise x10, nothing else: ATE 174.0 -> 62.2 mm, velocity NEES 186 -> 1.96, speed NEES
40 -> 1.08. x2: 110 mm, 70. Bias walks x10: 55.8 mm, 6.1. Pixel sigma x2: 89 mm, 112. The factor 10 is a round number set
before the run, not a fitted one. Added `imu10` on the other sequences and gyro/accelerometer alone.

## Step 5b result: the accelerometer white-noise density

ATE SE(3) mm, velocity NEES (3 dof, SE(3) alignment), speed NEES (1 dof):

| change | V2_01 | V2_02 | V1_01 | MH_01 | MH_03 |
|---|---|---|---|---|---|
| none | 174.0, 186, 40 | 79.5, 86, 43 | 41.9, 58, 23 | 104.8, 71, 25 | 176.0, 97, 32 |
| gyro and acc. white noise x10 | 62.2, 1.96, 1.08 | 61.2, 4.18, 1.90 | 52.3, 2.70, 1.14 | 74.0, 2.91, 1.33 | 95.9, 5.04, 2.60 |
| gyro only x10 | 267, 153, 21 | 59.2, 42, 22 | | | |
| accelerometer only x10 | 46.4, 2.22, 1.11 | running | | | |
| both x2 | 110, 70, 18 | | 41.8, 26, 11 | | |
| bias walks x10 | 55.8, 6.1, 3.6 | | 50.2, 12.7, 3.7 | | |
| pixel sigma x2 | 89.3, 112, 28 | | 43.2, 41, 15 | | |
| window 20 | 156, 166, 42 | | 43.3, 61, 25 | | |
| gate off | 250, 120, 72 | | diverged | | |
| start at EuRoC's b_a | 174.5, 186, 40 | | diverged (its b_a,y there is 0.41 m/s^2 off ours) | | |
| b_a prior 0.2 | 173.6, 184, 40 | | 42.0, 58, 23 | | |

Band for 23 samples [2.08, 4.08], detectable factor 1.61. The factor 10 was fixed before the run and is not a recommendation.

V2_02 accelerometer only x10: 54.6 mm, NEES 3.94, speed 2.04.

## Step 7a: the filter on real motion with exact truth and modelled noise (`simreal.py`, 4 runs each, seeds 40 to 43)

Band for 88 samples [2.51, 3.53], detectable factor 1.27. MH_01 motion: 2.86, inside (all frames 3.00). V2_01 motion: 3.97, OUTSIDE
(all frames 3.05). Velocity error 4 to 5 mm/s, the size the filter reports on real data, against 15 to 50 there.
V2_01 is a failure of 1.3 against the real 60 per dof, so it cannot be the cause of the symptom, but it is not waived. Test,
declared before the run: 12 new seeds (60 to 71), 264 samples, band [2.71, 3.30]. Inside: the first was a draw. Outside: the
filter has a small inconsistency on this motion.

Window (chapter 20, `win.py`), accelerometer density x10: V2_01 45.5 (known answer, reproduced) -> 41.6 mm. The window hardly
depends on it.

## Step 8, registered before V1_03 is opened: one look at the held-out flight

V1_03_difficult, two runs of our filter in one look: `base` and `a10` (accelerometer white noise x10, nothing else).
The diagnosis predicts: base speed NEES above 10; a10 velocity NEES (SE(3) alignment) at least 10 times below base; a10 ATE below
base. It does not predict that a10 is inside the band: 10 is not fitted. Any of the three failing refutes the general claim.
OpenVINS (`ov_vio`) is run on it at the same time, for comparison only.

OpenVINS smoke criterion (7b), before the first run: `ov_vio` on V2_01 within a factor 1.5 of the published 53 mm (35 to 80 mm), else
the driver `ov_run.cpp` is not a fair reference. Variants: `ov_vio` (their configuration, no SLAM features), `ov_vio_nocal` (no
online calibration), `ov_vio_10hz` (every second image, as ours), `ov_vio_imu10` (their white noises x10).

OpenVINS smoke on V2_01: FAIL (88.5 mm, limit 80). V2_02 55.5 mm (published 48). Its ATE is not used until the cause is
known. Test, written before the run: the published value is a mean of ten runs; ten first images (0 to 18, step 2) give the scatter.
If 53 lies inside the range the single run was a draw of a wide distribution; if not, driver or version differs.

## Step 7b, interim: OpenVINS on the same data, same scoring (one run each)

ATE SE(3) mm, velocity NEES (3 dof), speed NEES (1 dof):
| | V2_01 | V2_02 | V1_01 | MH_01 |
|---|---|---|---|---|
| ours, chapter 20 | 174.0, 186, 40 | 79.5, 86, 43 | 41.9, 58, 23 | 104.8, 71, 25 |
| `ov_vio` | 88.5, 138, 37 | 55.5, 119, 33 | 62.7, 66, 27 | 139.4, 77, 21 (starts 44 s in) |
| `ov_vio_nocal` | 163.3, 181, 44 | 55.1, 141, 37 | 64.3, 56, 25 | 182.4, 82, 22 |
| `ov_vio_10hz` | 138.3, 147, 39 | 84.3, 141, 36 | running | running |
OpenVINS with the sheet's densities is as overconfident as our filter on every flight. The NEES excess is not ours.

`ov_vio_10hz` V1_01 58.8, 47, 22; MH_01 84.3, 77, 21. `ov_vio_imu10` (white noises x10): V2_01 89.9, 1.92, 1.10; V2_02 104.4, 5.09,
2.03. The same change cures the NEES of an independent implementation. It does not improve that one's ATE (88.5 -> 89.9,
55.5 -> 104.4), so "larger noise gives better accuracy" is true of our filter only.
Scatter, declared before the run: ours on V2_01 from keyframes 1 to 6, base and a10, because one deterministic run is not a
distribution.

## Step 7a repeat: FAIL. The filter has its own, smaller inconsistency on V2_01's motion

12 new seeds: velocity NEES 6.87 at the 5 s samples, band [2.71, 3.30]; velocity error 12.8 mm/s against 4.0 in the first four
seeds; position 142 mm against 40. Exact truth, modelled noise. So a part of the error is the filter's. The mean velocity
error suggests a few bad seeds. Next: per seed; then on a bad seed one change at a time.
Expected per hypothesis, before the run: (T) diverged triangulations accepted by the gate: NEES jumps at one frame, and a
depth check on the landmark cures it. (G) the gate starving the filter after a jump: gate off cures it. (F) FEJ with a poor
first estimate at the start (0.05 m/s and 0.6 deg): bad seeds have large initial errors, standard Jacobians or a start at the truth cure it.

OpenVINS scatter on V2_01, nine first images: ATE 77, 78, 82, 84, 92, 101, 116, 118, 155 mm (median 92), NEES 128 to 167. The published
53 mm is below all of them, so by the criterion above this driver or this version (November 2025) is not the published system. Not
resolved. Its NEES result does not depend on it.

Per seed (7a repeat): NEES is high at the start and only there. Seeds 61, 64, 65, 66 have 200, 282, 305, 122 at t = 2 s and 0.9 to
8.3 at 10 s; from 10 s on every seed looks consistent. The 5 s-sample mean includes the sample at 2 s. It is a start-up
transient of chapter 20's EuRoC start (0.6 deg, 0.05 m/s) on a standing vehicle near its scene; `startup.py` tests its cause.

(Second slip: `runs.py scatter` started while `startup.py` was running, 9 processes; paused with SIGSTOP and continued afterwards.)

## Step 7a, cause: linearisation error of the first full-window update (`startup.py`, 24 seeds, 12 s)

Band for 24 runs [2.10, 4.06], detectable factor 1.58. Mean (median) velocity NEES at the first full-window update, t = 1 s:

| start drawn from | t = 0.5 s | 1 s | 4 s | 8 s |
|---|---|---|---|---|
| chapter 20's EuRoC sigmas (10 mrad, 50 mm/s) | 3.0 | 137.8 (48) | 17.9 (4.8) | 5.9 (2.6) |
| same, standard Jacobians | 3.0 | 141 (49) | 18.4 | 6.7 |
| same, gate off | 2.7 | 175 (111) | 41.8 | 2.7 |
| velocity 10 mm/s | 2.7 | 73 (37) | 9.6 | 2.8 |
| tilt 1 mrad | 3.0 | 38 (17) | 9.9 | 2.5 |
| small (1 mrad, 10 mm/s) | 2.8 | 2.3 (2.2) | 4.0 | 2.6 |

Not G, not FEJ. A Jacobian bug would leave the ratio high at a small start too; it goes to 2.3. After 1 s the start error is 0.05 to
0.1 m against points 1 to 3 m away, and the second-order pixel error, f (d/z)^2 / 2, is about 0.5 px and common to all
tracks. T was not tested separately. 2 of 12 long seeds kept 0.5 to 0.6 m of position error from it.
It is not the cause of the headline: `late.py`, all frames from 20 s after the start, base 192, 129, 58, 58, 83 (V2_01, V2_02,
V1_01, MH_01, MH_03); accelerometer noise x10 3.4 and 5.4 (V2), both x10 3.0, 3.1, 6.1 (V1_01, MH).

Scatter of our filter on V2_01, keyframes 1 to 6 as the start: base ATE 173.3 to 177.0 mm, NEES 173 to 216; a10 46.3 to 46.9 mm, NEES
2.2 to 3.9. The effect is not a draw.

## Step 8: held-out V1_03 (opened once). All three predictions hold

base: ATE 76.3 mm, velocity NEES 85.4, speed NEES 29.9. a10: 67.6 mm, 6.49, 2.52. Speed NEES of base above 10: yes. NEES at least
10 times lower: 13.2 times. ATE lower: yes, by 9 mm in one run each, which alone would show little. `ov_vio`: 71.1 mm, 115, 58.
a10 stays above the band there, as on V2_02 and (both noises x10) MH_03: a factor of about 1.3 to 2 over 3 is left.

## Conclusion

1. "3 times the published error" holds on V2_01 only. Ours over published stereo OpenVINS VIO / S-MSCKF: V2_01 3.3 / 2.1, V2_02 1.7 /
   0.48, V1_01 0.69 / 0.49, V1_03 1.3 / 0.39. OpenVINS run here at 20 Hz gives 77 to 155 mm on V2_01, not 53; at our 10 Hz, 138.
2. The overconfidence is real, on all six flights, and OpenVINS with the same densities has it too.
3. Cause: the accelerometer white-noise density of sensor.yaml (2.0e-3) used for a flying vehicle. Changing that number alone
   takes V2_01 from 174 to 46 mm and NEES from 186 to 2.2. It is a modelling choice; no default was changed and 10 is not a fit.
4. Not a cause: camera calibration, although its error on V2 is real and the filter recovers it.
5. No code bug found in `slamfoundry/estimation/vio.py`, so no fix and no regression test. Two weaknesses: the first full-window update is
   inconsistent from chapter 20's start (step 7a), and `triangulate` had no divergence check (repaired on 2026-12-24, step 9).
6. Not explained: what in flight makes the accelerometer error (vibration is likely and not shown: the V2 reference attitude is too
   noisy to isolate it); the remaining factor 1.3 to 2; why OpenVINS does not reach 53 mm on V2_01 here.

## Step 9, 2026-12-24: triangulations that leave the scene, found and repaired

Found by a smoke test of `likelihood.py`: in simulation, good points 6 m away were triangulated at 0.8 m or at 3000 km. Cause: full Gauss-Newton steps. The start is the
depth from one disparity; with noise-free pixels and a start twice too far or more, `vio.triangulate` misses the landmark by 6 m to 780 km.
Counted as "worse in squared pixel error than its own start": 12 to 21 tracks per real flight (0.05 to 0.10 %, five flights), 0.21 to 0.39 % in simulation.
Repair, in `vio.triangulate` and its compiled twin: halve a step that makes the error larger. Known answer, SciPy's Levenberg-Marquardt in inverse depth: all 147
bad cases saved from these flights now end within 1 % of its cost. Of 2431 ordinary tracks 2414 are unchanged to the last bit; the others overshot on the way.
Effect on the filter, sheet noise and accelerometer x10, five flights: ATE moves by at most 0.1 mm, velocity NEES by at most 0.04. The gate had rejected these tracks. So this is not
a cause of the overconfidence, and the numbers above stand.
In simulation the repair does move results: 16 flights of 60 s (seeds 700 to 715), mean pose NEES at 60 s 7.27 to 7.02, position RMS 41.5 to 41.0 mm. Chapters 20 and 32 are run again.

## Step 10, 2026-12-24: the noise from the innovations, without ground truth (`likelihood.py`)

Method: the likelihood of all features the filter tries, rejected ones included, as a function of the accelerometer density a (in units of the sheet's). Criteria in the script, written first.
- L0 PASS: states unchanged bit for bit; the sum obeys the chain rule.
- L1 PASS, simulation with true a = 10, 12 flights: found / true 0.96 to 1.13, mean log 0.020 +- 0.013.
- **L2 FAIL**, true a = 1: 0.44 to 1.46, five of 12 outside the factor 1.5. By the rule in the script no real flight was run.
- Cause, first explanation refuted: the width of the likelihood should predict the scatter. RMS of error over width 1.40 on 12 flights (limit 1.39) and 1.40 on 36 new ones (limit 1.23).
- Second explanation: the maximum was interpolated from three points a factor 2 apart on a lopsided curve. With the maximum searched on the same 36 flights, 2 (ll_max - ll_true) averages 1.38, inside
  [0.59, 1.51], so the likelihood is sound. The search still scatters by 0.64 in log a, downwards most: two flights fall to the lower end of the search, the highest is 1.86 times the truth. A flight holds
  little about a noise this small, because 1 px of pixel noise covers it. L2 asked for more than the data hold; it stays failed.
- What it can do in simulation: tell a = 10 from a = 1 on every flight. What is not known: whether it holds on real flights, where the pixel errors are 0.2 to 0.45 px and correlated, not 1 px and white.

## Step 11, 2026-12-24: the same method on real flights (`likelihood.py real`, `fresh`)

The rule was to stop after L2's failure. The author waived the stop, not the check. R1 to R3 stand as written before any run. Smoke PASS: V2_01 gives the published 174.0 mm and 139.27, and 46.4 mm and 2.22 at a = 10.
No ground truth enters the choice of a. NEES of the velocity, 3 is right; sheet's density -> density found:

| flight | a found | NEES | ATE (mm) |
|---|---|---|---|
| V2_01 | 14.7 | 185.6 -> 1.31 | 174.0 -> 46.7 |
| V2_02 | 17.4 | 85.9 -> 2.40 | 79.5 -> 55.4 |
| V1_01 | 9.6 | 58.1 -> 3.42 | 41.9 -> 45.7 |
| MH_01 | 11.6 | 70.7 -> 2.71 | 104.8 -> 71.1 |
| MH_03 | 14.2 | 97.5 -> 4.38 | 175.9 -> 99.2 |

- R1 PASS on all five: a maximum inside the grid, NEES at least 10 times lower. V2_01 ends below its band (2.08 to 4.08) and MH_03 above its own (2.15 to 3.99): the size is right, not every value.
- R2 PASS: largest over smallest 1.81. Geometric mean 13.24, fixed before V2_03 was opened.
- **R3 FAIL** on V2_03, new to this diagnosis: NEES 12053 -> 9.50 (limit 6), ATE 29.8 m -> 1.65 m. The filter is lost on this flight with either density.

## Step 12: why V2_03 fails

- First suspicion, wrong pixels, refuted (`v203.py`): ideal pixels on the same tracks still give 1.27 m (limit 0.15) and a NEES of 14.
- The tracks are missing, not wrong: 38 % of its frames have fewer than 6 usable points, once for 12.4 s, against 1 % on V2_02 and V1_01. In 29 % the left-to-right match finds nothing.
- Cause: in those frames the right image is 0.54 times as bright as the left (median; 0.95 in its other frames), and Lucas-Kanade assumes equal brightness. With both images histogram-equalised the same frames go from 0 to 41 matches.
- Cure tried on the whole filter (`equalize.py`, a = 13.24, conditions written first): **FAIL**. V2_03 falls from 1654 to 144.7 mm (limit 150) but its NEES is 7.47 (limit 6), and V2_01 gets 44 % worse
  (46.6 to 67.3 mm, limit 20 %). V2_02, V1_01 and MH_01 get 4 to 15 % worse, MH_03 33 % better. One run each. So equalising every image is not a default. Open: equalising only when the two images differ in
  brightness, and why V2_01 loses.

## Step 13, 2026-12-24: images of unequal brightness repaired in the tracker (`brightness.py`)

- How sensitive Lucas-Kanade is, exact known shift: at 98 % of the brightness 26 % of the matches are off by more than 0.1 px, at 50 % only 4 % of the corners are matched.
- First correction, mean and spread of the whole image: **FAIL** (B1, B2). 87 % within 0.1 px on exact pairs, limit 95 %: the mean depends on what each camera sees. The reference of that check was at fault too,
  because its "good" pairs differed by up to 5 %.
- Second correction, gain and offset from the patches around first matches: B3, B4 PASS (96 to 98 % within 0.1 px down to half the brightness). An uneven gain (20 % across the image) is hardly repaired: 61 %, 45 % as is.
  No threshold on the brightness is used: equal pairs keep their matches.
- Filter, a = 13.237, conditions F1 (V2_03 below 150 mm, NEES 1.5 to 6) and F2 (no other flight more than 20 % worse):

| version | V2_03 | other flights |
|---|---|---|
| trial, stereo only | F1 PASS, 131.4 mm, 5.89 | F2 PASS, -2.7 to +3.2 % |
| `klt_tracks`, stereo only | **F1 FAIL**, 137.5 mm, 6.14 | F2 PASS, -2.7 to +4.0 % |
| `klt_tracks(equal_exposure=False)`, in time too (in the library) | F1 PASS, 75.3 mm, 5.85 | **F2 FAIL**, MH_01 +28.8 %; others -17.8 to +6.5 % |

- Why F1's NEES stays near its limit: the density. With stereo only, the likelihood of V2_03 has its maximum at a = 24.2 (1.83 times the mean of the other five), NEES 2.70 there, inside the band 2.08 to 4.08.
  In time too, the likelihood is flat from 20 (NEES 3.40) to 40 and highest at 40, the end of the grid: by the rule of `likelihood.py` no value is found.
- Why F2 failed on MH_01: chance. The images tracked again with noise of 1 grey level, 6 seeds: without correction 63.5 to 93.9 mm (sd 13.5 %), median 77.5; with it 59.1 to 95.2, median 82.4 (+6 %). `spread`, which
  disturbed the pixels after tracking, had given 2.2 % and was the wrong measure: **one tracking run a flight cannot judge a limit of 20 %**. This holds for every comparison of front ends above that rests on one run
  (step 12, `equalize.py`, and the changes of the other flights here).
- V2_03 the same way: 515 to 2503 mm without correction, 98 to 147 stereo only, 69 to 107 in time too. The runs do not overlap.
- Open: V2_03 was used to find all this. A confirmation needs a flight that has not been looked at. `equal_exposure=True` stays the default, so no published number moves.
