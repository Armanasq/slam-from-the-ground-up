# Known issues

What is known to be wrong, untested or limited, beyond the failed checks that each chapter names at its top.

## Data

- EuRoC V2_01 to V2_03 do not match their published stereo calibration: rows are 1.8 px apart, where V1 and MH agree. One rotation between the
  cameras repairs all three; its cause is open (`tools/stereo_calib_check.py`). What it does to odometry cannot be settled on these flights:
  the three together show an effect of 4.3 mm over 2 s, and the same rotation changes V1_01 by 0.6 mm, at most 3.1. Chapters 10, 11, 12, 16, 20,
  21 and 32 use these flights
- The ground truth of KITTI 00 is too long at its start: 5.16 m over the first six frames, where scan registration gives 4.19 m and stereo cameras 4.28 m.
  At frames 100 and 1000 the three agree within about 2 %. How far the fault lasts has not been measured
- Chapter 15 has no loop-closure data from outside KITTI and EuRoC
- Chapter 26, M4: rests on the sequence it was developed on, and a third of the frames stop at the iteration cap

## Estimators

- Chapters 20 and 32, MSCKF: overconfident in flight, because the accelerometer's white-noise density from the data sheet is too small there
  (`docs/msckf-diagnosis.md`). The default is still the data sheet's. The likelihood of the innovations finds a
  better value without ground truth: 10 to 17 times the sheet's on five EuRoC flights, where the velocity NEES falls from between 58 and 186 to between 1.3 and 4.4 (3 is right).
  Its check on a sixth flight, V2_03, fails: that flight needs a still larger value (steps 10 to 13 there)
- `vio.klt_tracks` assumes images of equal brightness. On V2_03 the right one is half as bright for long stretches, and the MSCKF is off by up to metres. `equal_exposure=False` corrects it (69 to 107 mm over six
  tracking runs), but is not confirmed on a fresh flight, does not cover vignetting, and is off by default
- One run of the tracker per flight says little about small differences: on MH_01 noise of one grey level in the images moves the MSCKF's ATE by 13.5 % (standard deviation, six runs)
- Chapter 20: the sliding window does not fix its first estimates (FEJ). On simulated flights of 15 s its covariance is honest without
  it (`tools/window_nees.py`); longer flights and real ones have not been tested for this
- Chapters 10, 12 and 29: a tracked point keeps its latest descriptor. For odometry this is no loss that one run per dataset shows: chapter 16's
  system without loops has an ATE of 8.74 m with it and 7.04 m with a representative descriptor on KITTI 00, and 0.049 and 0.064 m on EuRoC V2_01.
  It costs matches when the camera comes back to a place, which these odometries never use; `slamfoundry.system` keeps the representative one
- `slamfoundry.system` asks since 25 December 2026 that the verifications of a loop agree (`Settings.loop_agree`, chapter 16). This refuses the wrong loop that bent EuRoC MH_03 by 24 cm, but the share of 0.1 was
  chosen on that flight, and a refusal delays a loop: the median of V2_02 rose by 5.6 mm, 0.1 mm more than the limit set before the test. A wrong pose that is confirmed twice still passes
- Chapter 06, N1: an EKF told odometry 4 times too noisy and measurements 4 times too precise is worse than the linear prediction allows
- Chapter 07: beside the road, stereo and Velodyne differ by a median of 7 to 8 cm at 3 to 7.5 m, on hedges and parked cars; why is only partly known
- Chapter 11: no semi-direct odometry works. The direct alignment without a motion prediction loses to features at low contrast (X2r); started from the previous motion, as `direct_vo` does, it does not
- Chapter 26: `lio.Odometry` flags a scan that matches too little of the map, but still puts it into the map unless nothing matched. The limit, 0.49, comes from one drive
- `lio.Odometry` runs on at its last speed while nothing matches. On KITTI 00 it found its map again at 40 of 40 places after 1 s without a scan, at 33 after 2 s and at 17 after 4 s. Where it did not, only the first good scan is flagged: the later ones match what the misplaced ones put into the map. With an IMU, `lio.LIO` found it at all 40 even after 4 s; that IMU was synthetic
- `lio.LIO` does not check its IMU. One impossible acceleration (55 m/s², from a jump of the ground truth) sent it 32 m off within 60 scans of KITTI 00; `share` fell from 0.6 to below 0.45, so `lost` says that something is wrong, not what
- `exotic.doppler_ransac`: with few static returns a chance agreement is as large as the true one. At one static return in ten the velocity was wrong in 86 % of simulated scans with 50 returns, 53 % with 100, 9 % with 200 and none with 500. A mask of a dozen returns proves nothing: right and wrong answers have masks of the same size there
- `vio.run_msckf` warns when its gate refuses more than half of the tracks. A smaller fault passes unseen: on V2_02 a start velocity wrong by 1 m/s kept about 90 % of the tracks in three of four directions, with an ATE of 0.4 to 0.7 m instead of below 0.1
- `direct.align_affine` does not say whether it converged, and a wrong minimum of `align_se3` shows only in a large RMS
- Chapter 29: masking people who sit still costs 2.5 mm per frame pair, and no gain is shown on walking_static
- Chapter 30: 73 % of the voxels labelled car are cars. The summed log-probabilities of `semantic.fuse_logprob` state too high a confidence, 3.3 points from the truth on average; divided by the number of views they are 1.3 points from it
- Chapter 35: the declared verdict rule rejects a true reproduction about 30 % of the time and stays, because it was declared. `repro.compare` is the one to use: errors of 5 % by design, up to 8.3 % when the runs
  fall into two groups. Two ORB-SLAM3 configurations have not been run

## Numbers

- The OpenBLAS in NumPy 1.26 takes an i9-13980HX for a much older processor and runs matrix products at less than half speed. Published
  times with large dense products include this. `python -m slamfoundry` says whether it happens on your machine
- Chapter 19 gives GTSAM the gyro noise without the half cell before each stamp, 2.1e-3 of the covariance at rest. `slamfoundry` equals a sum by hand there

## Mistakes in the input that nothing reports

The library checks what it is given where a wrong value can be told from a right one. These cannot, or are not yet:

- A quaternion with w last given to `pose.quat_to_R`, and an angle in degrees given to an exponential map. Both give a valid rotation
- `Noise.sigmas(1 / sigma)`, and an information given as `Noise.cov` or the reverse. After the solve chi2 is far from `dof`, and `graph.PoseGraph.covariance` warns
- A diagonal information given to a `PoseGraph` as the whitener L. The solve is silent, because a wrong loop closure leaves the same trace; `covariance` warns
  when the deviations are below 0.1 m and rad.
  A covariance given as L is reported after the solve, unless its deviations are above about 0.2 m or rad
- `T_BC` inverted, in `calib.run_vio`: an ATE of 54 m on 19 s of EuRoC V2_01 where 0.010 m is right. An IMU clock that is 50 ms late: 0.036 m
- Integer stamps in milliseconds from zero, and one stamp alone, in any unit
