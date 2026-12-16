# Chapter 24 ledger

## 2026-12-17 R1 and R6 FAIL in the smoke run, open

Both checks were written before the first run and are left as written. Work stopped until a test found each cause.

- R1 (a known transform of scan 0, exact correspondences: NDT must land within 0.02 m and 0.1 deg): 0.022 m and
  0.017 deg. Test: with 10 times the iterations and tol 1e-13 the answer does not move (0.02221581 m both times), so
  the solver has converged; the NDT score is lower at the result (-432.55) than at the true pose (-431.95), and its
  finite-difference gradient at the true pose is not zero. The minimum of the NDT cost itself is displaced from the
  truth, because each point is scored against cell Gaussians, not against the surface it came from. My 0.02 m bound
  was a guess, not derived. Post hoc check P1 records the score comparison.
- R6 (Monte Carlo spread of the point-to-plane estimate along the weakest direction must be within 0.67 to 1.5 times
  sigma / sqrt(lambda_min)): ratio 2.29 at sigma = 0.05 m. Tests: on a synthetic planar room with exact planes the
  ratio is 1.10 (weakest) and 1.26 (strongest direction), so the formula and the code hold where the model holds.
  On the KITTI pair the change of the re-associated point-to-plane residual has a standard deviation of 1.46 sigma at
  sigma = 0.05 m and 3.3 sigma at sigma = 0.01 m: re-association against a 0.5 m-voxel target of surfaces that are not
  planes adds residual noise of its own, which the "residual noise = sigma" model leaves out. Post hoc check P6
  repeats the comparison with the measured effective noise (76 mm): ratio 1.51, which still fails its 1.5 bound and
  stays failed. Three further tests, 300 runs each, on the same pair: the robust spread (MAD) gives the same ratio as
  the standard deviation (2.16 against 2.13), so it is not a few outliers; a sandwich covariance with per-point
  residual variances predicts 4.47 mm against 7.13 mm measured, so it is not unequal noise between points; with the
  associations held fixed at the converged pose, the spread is 0.98 times sigma / sqrt(lambda_min), associating once
  with the noisy points gives 1.64, and full ICP (re-associating every iteration) gives 2.13. The prediction is exact
  for the Gauss-Newton step; the excess is added by the association step. Post hoc check P6b records the
  fixed-association ratio.
- Cost: about 20 minutes. Detectable before the run: R1 yes, by evaluating the NDT gradient at the truth once; R6
  partly, by asking what noise a re-associated residual carries.
- Open: R1 and R6 stay failed as written. The owner may waive them and accept P1 and P6, or ask for new criteria.

## 2026-12-17 full run, outcomes

- R1 and R6 fail in the full run as in the smoke run (NDT 0.022 m; R6 ratio 2.20). Nothing was changed to make them pass.
- P6 (post hoc): ratio 1.43 in the full run, 1.51 in the smoke run. It passes its bound only with more samples, so it
  is not counted as explaining R6; P6b (fixed associations, ratio 1.06) is.
- Skew: by the rule declared before the run the verdict is "undecided" (alpha* +0.43 at seam 180 deg, -0.24 at seam 0,
  gains 2.2 % and 1.1 %). After this outcome, and labelled as such, validate.py also records the residual at alpha = 1
  (+2.1 % and +4.7 % over the raw scans) and the per-pair alpha* (-0.54 to +2.52). These are reported as measurements,
  not as checks, and the verdict was not re-derived from them.
- Basin: the point-to-plane translation edge equals the largest translation in the grid (10 m); the text says so.
- Screenshot review found an unsupported sentence (successful basin runs "ended in a neighbouring minimum"; the video
  "is one of them"). The basin data show the opposite: all successful point-to-plane runs end within 0.06 deg of each
  other at 0.50 deg from ground truth, one shared minimum off the reference. The sentence was replaced by these numbers
  (new measurements basin_p2pl_re_*), smoke and full rerun, outcomes unchanged. The exercise pair (scans 0 to 1, 2)
  also lands 0.21 and 0.32 m from ground truth from either the identity or the ground-truth start; cause found
  later by a separate test (below).

Follow-up test, 2026-12-17: the exercise-pair gap is reference error, and the basin offset is ICP bias.

- The ground truth for frames 0 to 13 of KITTI 00 is a constant-velocity stretch: speed 8.294 m/s changing by at most
  0.002 m/s per frame and per-frame rotation equal to 1e-4 deg; only 3 % of the rest of the sequence is that steady.
- A stereo visual odometry using the cameras only (SIFT, stereo depth, PnP; no LiDAR) was first checked where the
  ground truth varies (frames 15 to 56: within about 1 % in |t| and 0.01 to 0.08 deg). On frames 0 to 13 it agrees
  with ICP to 3 to 9 cm and both show the car accelerating from 6.5 to 8.3 m/s, while the ground truth stays flat.
  Frame 0 to 1: VO 0.677 m, ICP 0.657 m, ground truth 0.860 m.
- Ruled out by a test each: the Velodyne frame conversion (camera and Velodyne ground-truth norms differ by 1.6 mm,
  and the VO in the camera frame shows the same shortfall), preprocessing (every variant leaves |t| between 0.64 and
  0.75 m), motion distortion (de-skewing moves the result by at most 0.03 m), the 0.205 deg vertical-angle
  correction of CT-ICP (moves it by 0.02 m). Over all 4540 consecutive pairs the median ICP error is 0.041 m; pairs 0
  and 1 are in the worst 0.6 %, and the error correlates with neither speed (r = 0.08) nor yaw rate (r = 0.10).
- The 0.50 deg basin offset on pair 1000 to 1001 has a different cause. There the VO matches ground truth to 0.008 m
  and 0.06 deg; the offset is roll about the forward axis and moves with the settings (0.24 deg with 0.2/0.3 m
  voxels, 0.25 deg with d_max 0.5 m, 0.70 deg with d_max 5 m), so it is the minimum of this ICP cost as
  preprocessed. The basin paragraph's earlier claim that the reference's error set the threshold was wrong and was
  corrected.
- Residual risk: the VO is course code checked against ground truth on frames where ICP and ground truth agree, not
  against a published VO. slamkit's conversion (eq-kitti-velo) is correct.
